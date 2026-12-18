"""Cylindrical-mirror view obtained by ray tracing.

Geometry (units: pixels; the canvas is ``size x size`` and lies in the plane z = 0):
    * cylinder of radius ``radius`` and height ``height`` standing at the canvas centre;
    * a pinhole camera at distance ``cam_distance`` from the cylinder centre, looking at
      the cylinder, elevated by ``elevation`` degrees above the paper plane.

For every camera pixel we cast a ray, intersect it with the cylinder's side surface
(first hit from outside; pixels that see the black top cap or miss the cylinder are
invalid), reflect it about the radial normal and intersect the paper plane. This gives
``uv_from_canonical`` (camera pixel -> canvas coordinate). The inverse grid is built
by nearest-neighbour inversion because the mapping is smooth and monotonic.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .warps import View, lpw_sample

__all__ = ["CylindricalMirrorView", "build_mirror_grids"]


def _look_at(eye: torch.Tensor, target: torch.Tensor):
    forward = target - eye
    forward = forward / forward.norm()
    up_world = torch.tensor([0.0, 0.0, 1.0])
    right = torch.linalg.cross(forward, up_world)
    right = right / right.norm()
    up = torch.linalg.cross(right, forward)
    return forward, right, up


def build_mirror_grids(size: int, radius: float, height: float, cam_distance: float,
                       elevation: float, fov: float = 40.0):
    """Return (uv_from, uv_to, valid_from, valid_to).

    uv_from : (size, size, 2) canvas coordinate seen by each camera pixel (NaN = not a mirror pixel)
    uv_to   : (size, size, 2) camera-pixel coordinate for each canvas pixel (NaN = not visible in mirror)
    """
    el = math.radians(elevation)
    target = torch.tensor([0.0, 0.0, height / 2])
    eye = target + cam_distance * torch.tensor([math.cos(el), 0.0, math.sin(el)])
    fwd, right, up = _look_at(eye, target)
    half = math.tan(math.radians(fov) / 2)

    ys, xs = torch.meshgrid(torch.linspace(0, 1, size), torch.linspace(0, 1, size), indexing="ij")
    # camera basis: pixel (u, v) with v increasing downwards in image space
    a = (xs - 0.5) * 2 * half
    b = (0.5 - ys) * 2 * half
    dirs = fwd[None, None] + a[..., None] * right[None, None] + b[..., None] * up[None, None]
    d = dirs.reshape(-1, 3)
    e = eye.expand_as(d)

    # --- intersection with the infinite cylinder x^2 + y^2 = r^2 -------------
    a2 = (d[:, 0] ** 2 + d[:, 1] ** 2)
    b2 = 2 * (e[:, 0] * d[:, 0] + e[:, 1] * d[:, 1])
    c2 = e[:, 0] ** 2 + e[:, 1] ** 2 - radius ** 2
    disc = b2 ** 2 - 4 * a2 * c2
    hit = torch.zeros(d.shape[0], dtype=torch.bool)
    s_hit = torch.full((d.shape[0],), float("nan"))
    ok = disc > 0
    sqrt = torch.sqrt(torch.clamp(disc, min=0))
    for s in ((-b2 - sqrt) / (2 * a2.clamp(min=1e-9)), (-b2 + sqrt) / (2 * a2.clamp(min=1e-9))):
        z = e[:, 2] + s * d[:, 2]
        valid = ok & (s > 1e-6) & (z >= 0) & (z <= height) & ~hit
        s_hit = torch.where(valid, s, s_hit)
        hit |= valid
    q = e + s_hit[:, None] * d
    # --- top cap occlusion ------------------------------------------------------
    s_cap = (height - e[:, 2]) / d[:, 2].clamp(min=-1e9, max=1e9)
    cap = e + s_cap[:, None] * d
    cap_hit = (s_cap > 1e-6) & (s_cap < s_hit) & ((cap[:, 0] ** 2 + cap[:, 1] ** 2) <= radius ** 2)
    hit &= ~cap_hit

    # --- reflection and paper intersection ---------------------------------------
    n = torch.stack([q[:, 0] / radius, q[:, 1] / radius, torch.zeros_like(q[:, 0])], -1)
    dn = (d * n).sum(-1, keepdim=True)
    r = d - 2 * dn * n
    with torch.no_grad():
        t = torch.where(r[:, 2] < -1e-9, -q[:, 2] / r[:, 2].clamp(max=-1e-9), torch.full_like(q[:, 2], -1.0))
    p = q + t[:, None] * r
    valid = hit & (t > 0)
    valid &= (p[:, 0].abs() <= size / 2) & (p[:, 1].abs() <= size / 2)
    uv_from = torch.stack([p[:, 0] / size + 0.5, p[:, 1] / size + 0.5], -1)
    uv_from = torch.where(valid[:, None], uv_from, torch.full_like(uv_from, float("nan"))).view(size, size, 2)

    # --- inverse grid: splat camera pixels onto the canvas, fill holes with nearest ----
    import numpy as np
    from scipy import ndimage

    cam_uv = torch.stack([xs.reshape(-1), ys.reshape(-1)], -1)          # normalised camera coords
    cx = ((uv_from[..., 0].reshape(-1) * size).round().long()).clamp(0, size - 1)
    cy = ((uv_from[..., 1].reshape(-1) * size).round().long()).clamp(0, size - 1)
    vflat = valid
    inv = np.full(size * size, -1, dtype=np.int64)
    inv[(cy[vflat] * size + cx[vflat]).numpy()] = torch.nonzero(vflat).flatten().numpy()
    filled, (iy, ix) = ndimage.distance_transform_edt(inv.reshape(size, size) < 0, return_indices=True)
    inv_filled = inv.reshape(size, size)[iy, ix]
    dist = ndimage.distance_transform_edt(inv.reshape(size, size) < 0)
    uv_to = cam_uv[torch.from_numpy(inv_filled.reshape(-1))].view(size, size, 2)
    uv_to = F.avg_pool2d(uv_to.permute(2, 0, 1)[None], 3, stride=1, padding=1)[0].permute(1, 2, 0)
    uv_to = torch.where(torch.from_numpy(dist)[..., None] > 4.0, torch.full_like(uv_to, float("nan")), uv_to)
    return uv_from, uv_to


class CylindricalMirrorView(View):
    def __init__(self, size: int = 1024, radius: float | None = None, height: float | None = None,
                 cam_distance: float | None = None, elevation: float = 40.0, fov: float = 35.0,
                 levels: int = 5):
        radius = radius or 0.18 * size
        height = height or 0.22 * size
        cam_distance = cam_distance or 1.0 * size
        super().__init__(name="cylindrical_mirror", levels=levels,
                         extra=dict(radius=radius, height=height, cam_distance=cam_distance,
                                    elevation=elevation, fov=fov))
        self.size = size
        self._grids = {}

    def grids(self, size: int | None = None):
        """Ray-traced grids for a canvas of ``size`` pixels (cached per size)."""
        size = size or self.size
        if size not in self._grids:
            scale = size / self.size
            geom = {k: v * scale for k, v in self.extra.items()}
            self._grids[size] = build_mirror_grids(size, **geom)
        return self._grids[size]

    def uv_to_canonical(self, h, w):
        return self.grids(h)[1]

    def uv_from_canonical(self, h, w):
        return self.grids(h)[0]

    def render_scene(self, canonical: torch.Tensor) -> torch.Tensor:
        """What the camera sees: mirrored region + the rest of the paper seen directly."""
        uv_from, _ = self.grids()
        img = canonical if canonical.ndim == 4 else canonical.unsqueeze(0)
        scene = lpw_sample(img, uv_from, self.levels)  # reflection region (NaN elsewhere)
        # direct view of the paper for non-mirror pixels
        geom = self.extra
        el = math.radians(geom["elevation"])
        target = torch.tensor([0.0, 0.0, geom["height"] / 2])
        cam = target + geom["cam_distance"] * torch.tensor([math.cos(el), 0.0, math.sin(el)])
        fwd, right, up = _look_at(cam, target)
        half = math.tan(math.radians(geom["fov"]) / 2)
        ys, xs = torch.meshgrid(torch.linspace(0, 1, self.size), torch.linspace(0, 1, self.size), indexing="ij")
        a = (xs - 0.5) * 2 * half
        b = (0.5 - ys) * 2 * half
        dirs = fwd[None, None] + a[..., None] * right[None, None] + b[..., None] * up[None, None]
        t = -cam[2] / dirs[..., 2].clamp(max=-1e-9)
        p = cam + t[..., None] * dirs
        uv_paper = torch.stack([p[..., 0] / self.size + 0.5, p[..., 1] / self.size + 0.5], -1)
        direct = lpw_sample(img, uv_paper, self.levels)
        mirror_px = ~torch.isnan(uv_from).any(-1)[None, None]
        out = torch.where(mirror_px, scene, direct)
        # black top cap
        s_cap = (geom["height"] - cam[2]) / dirs[..., 2].clamp(max=-1e-9)
        cap = cam + s_cap[..., None] * dirs
        cap_px = ((s_cap > 0) & ((cap[..., 0] ** 2 + cap[..., 1] ** 2) <= geom["radius"] ** 2))[None, None]
        return torch.where(cap_px, torch.full_like(out, -1.0), out)
