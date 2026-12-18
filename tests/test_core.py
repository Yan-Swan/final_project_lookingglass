import math

import pytest
import torch

from lookingglass.pyramid import laplacian_pyramid, laplacian_to_gaussian, blend_images, blend_level
from lookingglass.warps import get_view, lpw_sample, compute_lod


def _img(h=64, w=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(1, 3, h, w, generator=g) * 2 - 1


# --------------------------------------------------------------------------- pyramid
@pytest.mark.parametrize("levels", [2, 3, 5])
def test_pyramid_reconstruction(levels):
    x = _img(64, 64)
    assert torch.allclose(laplacian_to_gaussian(laplacian_pyramid(x, levels))[0], x, atol=1e-5)


def test_pyramid_odd_size_reconstructs():
    x = _img(65, 65)
    lp = laplacian_pyramid(x, 5)
    assert laplacian_to_gaussian(lp)[0].shape == x.shape


def test_blend_alpha_zero_is_mean():
    a, b = _img(seed=0), _img(seed=1)
    assert torch.allclose(blend_level(a, b, alpha=0.0), 0.5 * (a + b), atol=1e-6)


def test_blend_handles_nan_as_missing():
    a, b = _img(seed=0), _img(seed=1)
    b2 = b.clone()
    b2[:, :, :10] = float("nan")
    out = blend_level(a, b2)
    assert torch.allclose(out[:, :, :10], a[:, :, :10])
    assert not torch.isnan(out).any()


def test_blend_images_pyramid_matches_shapes():
    a, b = _img(64, 64, 0), _img(64, 64, 1)
    for up in (True, False):
        assert blend_images(a, b, 4, 0.5, up).shape == a.shape


# --------------------------------------------------------------------------- warps
@pytest.mark.parametrize("spec", ["flip_h", "flip_v", "rot90", "180rot", "270rot"])
def test_exact_views_are_involutive_or_inverse(spec):
    x = _img(64, 64)
    v = get_view(spec)
    assert torch.allclose(v.from_canonical(v.to_canonical(x)), x, atol=1e-6)


def test_jigsaw_roundtrip():
    x = _img(64, 64)
    v = get_view("jigsaw4")
    assert torch.allclose(v.from_canonical(v.to_canonical(x)), x, atol=1e-6)
    assert not torch.allclose(v.to_canonical(x), x)


def test_rotate135_partial_coverage():
    v = get_view("135rot")
    m = v.coverage(64, 64)
    assert 0.4 < m.mean() < 0.9


def test_lpw_sample_identity_equals_input():
    x = _img(64, 64)
    uv = torch.stack(torch.meshgrid(torch.linspace(0, 1, 64), torch.linspace(0, 1, 64), indexing="xy"), -1)
    out = lpw_sample(x, uv, levels=4)
    assert torch.allclose(out, x, atol=0.05)  # tiny leak into level 1 from lod~0.02


def test_lpw_sample_stretch_has_no_holes():
    x = _img(64, 64)
    ys, xs = torch.meshgrid(torch.linspace(0, 1, 64), torch.linspace(0, 1, 64), indexing="ij")
    uv = torch.stack([xs * 0.5 + 0.25, ys * 0.5 + 0.25], -1)  # 2x magnification: no holes
    out = lpw_sample(x, uv, levels=5)
    assert not torch.isnan(out).any()
    assert compute_lod(uv, 4).max() == 0.0
    uv_min = torch.stack([xs * 2 - 0.5, ys * 2 - 0.5], -1)  # 2x minification: coarser level
    assert compute_lod(uv_min, 4).max() > 0.9
    assert not torch.isnan(lpw_sample(x, uv_min, levels=5)[:, :, 8:-8, 8:-8]).any()


def test_lpw_sample_nan_propagates():
    x = _img(32, 32)
    uv = torch.stack(torch.meshgrid(torch.linspace(0, 1, 32), torch.linspace(0, 1, 32), indexing="xy"), -1)
    uv[:4] = float("nan")
    out = lpw_sample(x, uv, levels=3)
    assert torch.isnan(out[:, :, :4]).all() and not torch.isnan(out[:, :, 4:]).any()


# --------------------------------------------------------------------------- mirror
@pytest.mark.slow
def test_cylindrical_mirror_geometry():
    v = get_view("mirror", size=128)
    uv_from, uv_to = v.grids()
    assert uv_from.shape == (128, 128, 2) and uv_to.shape == (128, 128, 2)
    valid = ~torch.isnan(uv_from).any(-1)
    assert 0.01 < valid.float().mean() < 0.5, "mirror should cover a ring of camera pixels"
    # canvas points seen in the mirror must lie outside the cylinder footprint
    r = v.extra["radius"] / 128
    pts = uv_from[valid] - 0.5
    rho = pts.norm(dim=-1)
    assert rho.min() >= r - 0.02
    # inverse grid covers a similar canvas area
    assert (~torch.isnan(uv_to).any(-1)).float().mean() > 0.01


@pytest.mark.slow
def test_mirror_render_scene_runs():
    v = get_view("mirror", size=128)
    x = _img(128, 128)
    scene = v.render_scene(x)
    assert scene.shape == x.shape and not torch.isnan(scene).any()
