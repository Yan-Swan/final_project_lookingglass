"""Laplacian pyramid construction, reconstruction and multi-view blending.

Conventions
-----------
* Images are float tensors with shape (B, C, H, W) or (C, H, W), range [-1, 1].
* A Laplacian pyramid is a list ``[L_0, ..., L_{n-2}, G_{n-1}]`` where ``L_k`` is the
  difference between Gaussian level ``k`` and the upsampled level ``k + 1``, and the
  last entry is the coarsest Gaussian level.
* Missing pixels (views that do not cover the whole canvas) are represented by NaN.
"""

from __future__ import annotations

from typing import List

import torch
import torch.nn.functional as F

__all__ = [
    "pyr_down",
    "pyr_up",
    "gaussian_pyramid",
    "laplacian_pyramid",
    "laplacian_to_gaussian",
    "blend_pyramids",
    "blend_images",
]


def _as_batch(x: torch.Tensor):
    squeeze = x.ndim == 3
    if squeeze:
        x = x.unsqueeze(0)
    return x, squeeze


def pyr_down(x: torch.Tensor) -> torch.Tensor:
    """2x downsample by 2x2 block averaging (NaN-aware)."""
    x, squeeze = _as_batch(x)
    b, c, h, w = x.shape
    h_even, w_even = h - h % 2, w - w % 2
    x = x[:, :, :h_even, :w_even]
    x = x.view(b, c, h_even // 2, 2, w_even // 2, 2)
    x = x.permute(0, 1, 2, 4, 3, 5).reshape(b, c, h_even // 2, w_even // 2, 4)
    out = torch.nanmean(x, dim=-1)
    return out.squeeze(0) if squeeze else out


def pyr_up(x: torch.Tensor, size=None) -> torch.Tensor:
    """2x upsample (bilinear). ``size`` overrides the output spatial size."""
    x, squeeze = _as_batch(x)
    if size is None:
        out = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
    else:
        out = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
    return out.squeeze(0) if squeeze else out


def gaussian_pyramid(x: torch.Tensor, levels: int) -> List[torch.Tensor]:
    gp = [x]
    for _ in range(levels - 1):
        gp.append(pyr_down(gp[-1]))
        if min(gp[-1].shape[-2:]) < 2:
            break
    return gp


def laplacian_pyramid(x: torch.Tensor, levels: int) -> List[torch.Tensor]:
    """Build a Laplacian pyramid with at most ``levels`` levels."""
    gp = gaussian_pyramid(x, levels)
    lp: List[torch.Tensor] = []
    for i in range(len(gp) - 1):
        lp.append(gp[i] - pyr_up(gp[i + 1], size=gp[i].shape[-2:]))
    lp.append(gp[-1])
    return lp


def laplacian_to_gaussian(lp: List[torch.Tensor]) -> List[torch.Tensor]:
    """Reconstruct all Gaussian levels from a Laplacian pyramid (finest first)."""
    gp = [lp[-1]]
    for i in range(len(lp) - 2, -1, -1):
        gp.append(lp[i] + pyr_up(gp[-1], size=lp[i].shape[-2:]))
    gp.reverse()
    return gp


def reconstruct(lp: List[torch.Tensor]) -> torch.Tensor:
    return laplacian_to_gaussian(lp)[0]


def _nan_safe(x: torch.Tensor) -> torch.Tensor:
    return torch.where(torch.isnan(x), torch.zeros_like(x), x)


def blend_level(a: torch.Tensor, b: torch.Tensor, alpha: float = 0.5) -> torch.Tensor:
    """Blend two pyramid levels.

    Follows the value-weighted average of the LookingGlass paper:
        avg  = (a + b) / 2
        vavg = (|a| a + |b| b) / (|a| + |b|)
        out  = avg + alpha * (vavg - avg)
    ``alpha = 0`` is a plain average, ``alpha = 1`` favours the view with the larger
    magnitude (keeps high-contrast details). NaN entries are treated as missing.
    """
    a_s, b_s = _nan_safe(a), _nan_safe(b)
    valid = ~(torch.isnan(a) | torch.isnan(b))
    avg = 0.5 * (a_s + b_s)
    aa, ab = a_s.abs(), b_s.abs()
    vavg = (aa * a_s + ab * b_s) / torch.clamp(aa + ab, min=1e-8)
    out = avg + alpha * (vavg - avg)
    out = torch.where(torch.isnan(a), b_s, out)
    out = torch.where(torch.isnan(b), a_s, out)
    return torch.where(valid | torch.isnan(a) | torch.isnan(b), out, torch.zeros_like(out))


def blend_pyramids(lp1: List[torch.Tensor], lp2: List[torch.Tensor], alpha: float = 0.5) -> List[torch.Tensor]:
    if len(lp1) != len(lp2):
        raise ValueError(f"pyramid depth mismatch: {len(lp1)} vs {len(lp2)}")
    return [blend_level(a, b, alpha) for a, b in zip(lp1, lp2)]


def blend_images(img1: torch.Tensor, img2: torch.Tensor, levels: int = 5,
                 alpha: float = 0.5, use_pyramid: bool = True) -> torch.Tensor:
    """Blend two images either in Laplacian-pyramid space or by plain averaging."""
    img1, img2 = torch.as_tensor(img1), torch.as_tensor(img2)
    if img1.ndim == 3:
        img1, img2 = img1.unsqueeze(0), img2.unsqueeze(0)
    if img1.shape != img2.shape:
        raise ValueError(f"image shape mismatch: {tuple(img1.shape)} vs {tuple(img2.shape)}")
    if not use_pyramid:
        return blend_level(img1, img2, alpha)
    lp1, lp2 = laplacian_pyramid(img1, levels), laplacian_pyramid(img2, levels)
    out = reconstruct(blend_pyramids(lp1, lp2, alpha))
    # reconstruct() may differ in size by one pixel on odd canvases
    if out.shape[-2:] != img1.shape[-2:]:
        out = F.interpolate(out, size=img1.shape[-2:], mode="bilinear", align_corners=False)
    return out
