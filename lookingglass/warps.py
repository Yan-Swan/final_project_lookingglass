"""View transforms and Laplacian-pyramid warping (LPW).

A *view* maps between the canonical canvas (the image that gets printed) and the
image a diffusion model is prompted with for that view (e.g. what a camera sees
in the mirror). Every view exposes two sampling grids:

* ``uv_to_canonical``   : (H, W, 2)  for each canonical pixel, where to sample in the view image
* ``uv_from_canonical`` : (H, W, 2)  for each view pixel,     where to sample in the canonical image

Grid coordinates are normalised to [0, 1]; NaN marks pixels not covered by the other
side (partial views such as a mirror). Exact transforms (flips, 90 degree rotations,
jigsaw permutations) are applied without interpolation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Optional

import torch
import torch.nn.functional as F

from .pyramid import gaussian_pyramid

__all__ = ["lpw_sample", "compute_lod", "IdentityView", "FlipView", "Rot90View",
           "JigsawView", "RotateView", "get_view"]


# --------------------------------------------------------------------------- #
# LOD-aware sampling
# --------------------------------------------------------------------------- #
def compute_lod(uv: torch.Tensor, max_lod: int) -> torch.Tensor:
    """Level-of-detail per pixel from the Jacobian norm of a sampling grid.

    lod = log2(max(||d(u)/d(x)||, ||d(v)/d(x)||)), clamped to [0, max_lod].
    """
    u, v = uv[..., 0], uv[..., 1]
    du = torch.sqrt(F.pad(u[1:, :] - u[:-1, :], (0, 0, 1, 0)) ** 2
                    + F.pad(u[:, 1:] - u[:, :-1], (1, 0, 0, 0)) ** 2)
    dv = torch.sqrt(F.pad(v[1:, :] - v[:-1, :], (0, 0, 1, 0)) ** 2
                    + F.pad(v[:, 1:] - v[:, :-1], (1, 0, 0, 0)) ** 2)
    # normalised -> pixel units (identity mapping gives a Jacobian of 1 pixel per pixel)
    jac = torch.maximum(du, dv) * uv.shape[1]
    lod = torch.log2(torch.clamp(jac, min=1.0))  # magnification never needs a coarser level
    return torch.clamp(lod, min=0.0, max=float(max_lod))


def lpw_sample(img: torch.Tensor, uv: torch.Tensor, levels: int = 5,
               mode: str = "bilinear") -> torch.Tensor:
    """Sample ``img`` at normalised coordinates ``uv`` using a Gaussian pyramid.

    img : (1, C, H, W).  uv : (H', W', 2) in [0, 1] (NaN = missing).
    Pixels whose local magnification is high are read from coarser pyramid levels,
    which avoids holes and aliasing when a view is stretched or squeezed.
    Returns (1, C, H', W') with NaN where ``uv`` is NaN.
    """
    if img.ndim == 3:
        img = img.unsqueeze(0)
    c = img.shape[1]
    gp = gaussian_pyramid(img, levels)
    n = len(gp)
    target = uv.shape[:2]
    layers = [F.interpolate(g, size=target, mode="bilinear", align_corners=True) for g in gp]
    stack = torch.stack(layers, dim=2)  # (1, C, L, H', W')
    lod = compute_lod(uv, max_lod=n - 1)
    lod_n = 2 * lod / max(n - 1, 1) - 1.0
    grid = uv.clone()
    grid = 2 * grid - 1
    # grid_sample expects (x, y, z): z indexes the pyramid level
    grid = torch.cat([grid, lod_n.unsqueeze(-1)], dim=-1)  # (H', W', 3) -> (x=u, y=v, z=lod)
    grid = grid.unsqueeze(0).unsqueeze(0).to(stack.dtype)  # (1, 1, H', W', 3) for 5D grid_sample
    missing = torch.isnan(uv).any(-1)
    grid = torch.where(torch.isnan(grid), torch.full_like(grid, -2.0), grid)
    out = F.grid_sample(stack, grid, mode=mode, padding_mode="zeros", align_corners=True)
    out = out.squeeze(2)  # (1, C, H', W')
    out = torch.where(missing[None, None].expand_as(out), torch.full_like(out, float("nan")), out)
    return out


# --------------------------------------------------------------------------- #
# Views
# --------------------------------------------------------------------------- #
@dataclass
class View:
    """Base class: identity view (the canonical canvas itself)."""
    name: str = "identity"
    levels: int = 5
    extra: dict = field(default_factory=dict)

    # exact (interpolation-free) transforms; None -> fall back to grid sampling
    exact_to: Optional[Callable[[torch.Tensor], torch.Tensor]] = None
    exact_from: Optional[Callable[[torch.Tensor], torch.Tensor]] = None

    def uv_to_canonical(self, h: int, w: int) -> torch.Tensor:
        return _identity_grid(h, w)

    def uv_from_canonical(self, h: int, w: int) -> torch.Tensor:
        return _identity_grid(h, w)

    def to_canonical(self, img: torch.Tensor) -> torch.Tensor:
        """Map an image generated for this view into the canonical frame."""
        if self.exact_to is not None:
            return self.exact_to(img)
        return lpw_sample(img, self.uv_to_canonical(img.shape[-2], img.shape[-1]), self.levels)

    def from_canonical(self, img: torch.Tensor) -> torch.Tensor:
        """Map a canonical image into this view's frame."""
        if self.exact_from is not None:
            return self.exact_from(img)
        return lpw_sample(img, self.uv_from_canonical(img.shape[-2], img.shape[-1]), self.levels)

    def coverage(self, h: int, w: int, device="cpu") -> torch.Tensor:
        """(1, 1, H, W) mask of canonical pixels covered by this view."""
        uv = self.uv_to_canonical(h, w).to(device)
        return (~torch.isnan(uv).any(-1))[None, None].float()

    def render_scene(self, canonical: torch.Tensor) -> torch.Tensor:
        """Optional photo-like preview (used by the mirror view)."""
        return self.from_canonical(canonical)


def _identity_grid(h: int, w: int) -> torch.Tensor:
    v = torch.linspace(0, 1, h).view(-1, 1).expand(h, w)
    u = torch.linspace(0, 1, w).view(1, -1).expand(h, w)
    return torch.stack([u, v], dim=-1)


class IdentityView(View):
    name = "identity"
    exact_to = staticmethod(lambda x: x)
    exact_from = staticmethod(lambda x: x)


class FlipView(View):
    """Horizontal / vertical flip (involutive)."""
    def __init__(self, axis: str = "h", levels: int = 5):
        super().__init__(name=f"flip_{axis}", levels=levels)
        self.dims = [3] if axis == "h" else [2]
        self.exact_to = self._flip
        self.exact_from = self._flip

    def _flip(self, x):
        return torch.flip(x, self.dims)


class Rot90View(View):
    """Exact 90 / 180 / 270 degree rotation (involutive for 180)."""
    def __init__(self, k: int = 1, levels: int = 5):
        super().__init__(name=f"rot90_{k}", levels=levels)
        self.k = k % 4
        self.exact_to = lambda x: torch.rot90(x, self.k, [2, 3])
        self.exact_from = lambda x: torch.rot90(x, -self.k, [2, 3])


class JigsawView(View):
    """Permutation of an n x n grid of tiles (Geng et al., 2024)."""
    def __init__(self, n: int = 3, seed: int = 0, levels: int = 5):
        super().__init__(name=f"jigsaw{n}x{n}", levels=levels)
        g = torch.Generator().manual_seed(seed)
        self.perm = torch.randperm(n * n, generator=g)
        self.inv = torch.argsort(self.perm)
        self.n = n
        self.exact_to = lambda x: self._shuffle(x, self.inv)
        self.exact_from = lambda x: self._shuffle(x, self.perm)

    def _shuffle(self, x, perm):
        n = self.n
        b, c, h, w = x.shape
        h, w = h - h % n, w - w % n
        x = x[:, :, :h, :w]
        tiles = x.view(b, c, n, h // n, n, w // n).permute(0, 1, 2, 4, 3, 5).reshape(b, c, n * n, h // n, w // n)
        tiles = tiles[:, :, perm]
        return tiles.view(b, c, n, n, h // n, w // n).permute(0, 1, 2, 4, 3, 5).reshape(b, c, h, w)


class RotateView(View):
    """Arbitrary-angle rotation about the centre; corners outside the canvas are NaN."""
    def __init__(self, degrees: float = 135.0, levels: int = 5):
        super().__init__(name=f"rot{int(degrees)}", levels=levels)
        self.deg = degrees

    def _grid(self, h: int, w: int, sign: float) -> torch.Tensor:
        ys, xs = torch.meshgrid(torch.linspace(0, 1, h), torch.linspace(0, 1, w), indexing="ij")
        cx = cy = 0.5
        aspect = w / h
        x = (xs - cx) * aspect
        y = ys - cy
        th = math.radians(self.deg) * sign
        xr = x * math.cos(th) + y * math.sin(th)
        yr = -x * math.sin(th) + y * math.cos(th)
        u = xr / aspect + cx
        v = yr + cy
        uv = torch.stack([u, v], -1)
        inside = (u >= 0) & (u <= 1) & (v >= 0) & (v <= 1)
        return torch.where(inside[..., None], uv, torch.full_like(uv, float("nan")))

    def uv_to_canonical(self, h, w):
        return self._grid(h, w, -1.0)

    def uv_from_canonical(self, h, w):
        return self._grid(h, w, 1.0)


def get_view(spec: str, size: int = 1024, seed: int = 0) -> View:
    """Build a view from a short name, e.g. 'identity', 'flip_h', 'rot90', '135rot', 'jigsaw'."""
    s = spec.lower()
    if s in ("identity", "none", "direct"):
        return IdentityView()
    if s in ("flip_h", "horizontal"):
        return FlipView("h")
    if s in ("flip_v", "vertical"):
        return FlipView("v")
    if s in ("rot90", "90rot", "90flip"):
        return Rot90View(1)
    if s == "180rot":
        return Rot90View(2)
    if s == "270rot":
        return Rot90View(3)
    if s.endswith("rot"):
        return RotateView(float(s[:-3]))
    if s.startswith("jigsaw"):
        return JigsawView(int(s[6:]) if len(s) > 6 else 3, seed=seed)
    if s.startswith("mirror"):
        from .mirror import CylindricalMirrorView
        return CylindricalMirrorView(size=size, **dict(kv.split("=") for kv in s.split(":")[1:]) if ":" in s else {})
    raise ValueError(f"unknown view spec: {spec}")
