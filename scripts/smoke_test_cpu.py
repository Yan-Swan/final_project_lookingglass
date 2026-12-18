"""CPU smoke test: runs the full multi-view sampling loop with the mock backend.

Usage:  python scripts/smoke_test_cpu.py [--out results/smoke]
Checks (exit code 1 on failure):
  * loop runs for every built-in view without NaN in the canonical image
  * with 2 views, view 2's image equals the canonical image warped into view 2
  * ablation switches (no pyramid blending / no LPW / no correction) run
  * mirror view: hidden pattern appears in the mirrored canvas region
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lookingglass import SamplingConfig, generate, get_view  # noqa: E402
from lookingglass.mock import MockBackend  # noqa: E402
from lookingglass.warps import IdentityView  # noqa: E402


def to_pil(t):
    from PIL import Image
    x = ((t[0].clamp(-1, 1) + 1) * 127.5).byte().permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(x)


def save(t, path):
    to_pil(t).save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/smoke")
    ap.add_argument("--size", type=int, default=128)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    backend = MockBackend()
    size = args.size

    # 1. single view baseline
    cfg = SamplingConfig(num_steps=6, seed=0)
    r = generate(backend, ["a"], [IdentityView()], cfg, size=size, verbose=False)
    assert r.canonical.shape == (1, 3, size, size) and not torch.isnan(r.canonical).any()
    save(r.canonical, f"{args.out}/single_view.png")
    print("[ok] single view")

    # 2. two views with different transforms
    for spec in ["flip_h", "rot90", "135rot", "jigsaw4"]:
        v = get_view(spec)
        r = generate(backend, ["a", "b"], [IdentityView(), v], cfg, size=size, verbose=False)
        assert not torch.isnan(r.canonical).any(), spec
        assert not torch.isnan(r.views[v.name]).any(), spec
        # view-2 image must be consistent with the canvas in the covered region
        warped = v.from_canonical(r.canonical)
        m = ~torch.isnan(warped)
        err = (warped[m] - r.views[v.name][m]).abs().mean().item()
        assert err < 0.25, f"{spec}: view inconsistency {err:.3f}"
        save(r.canonical, f"{args.out}/two_views_{spec}_canvas.png")
        save(r.views[v.name], f"{args.out}/two_views_{spec}_view2.png")
        print(f"[ok] two views {spec}  (view consistency err {err:.3f})")

    # 3. ablation switches
    for name, kw in {"no_pyramid": dict(use_pyramid_blending=False),
                     "no_lpw": dict(use_lpw=False),
                     "no_correction": dict(use_correction=False)}.items():
        c = SamplingConfig(num_steps=4, seed=0, **kw)
        r = generate(backend, ["a", "b"], [IdentityView(), get_view("flip_h")], c, size=size, verbose=False)
        assert not torch.isnan(r.canonical).any(), name
        print(f"[ok] ablation {name}")

    # 4. cylindrical mirror: pattern 'b' must show up in the mirrored canvas region
    v = get_view("mirror", size=size)
    r = generate(backend, ["a", "b"], [IdentityView(), v], cfg, size=size, verbose=False)
    assert not torch.isnan(r.canonical).any()
    scene = v.render_scene(r.canonical)
    save(r.canonical, f"{args.out}/mirror_canvas.png")
    save(scene, f"{args.out}/mirror_scene.png")
    # view consistency: the camera image must equal the canvas warped into the camera
    warped = v.from_canonical(r.canonical)
    uv_from, _ = v.grids()
    m = ~torch.isnan(uv_from).any(-1)
    err = (warped[0, :, m] - r.views[v.name][0, :, m]).abs().mean().item()
    _, uv_to = v.grids()
    covered = ~torch.isnan(uv_to).any(-1)
    img = r.canonical[0].mean(0)
    print(f"     view consistency err {err:.3f}; mean brightness inside mirrored region "
          f"{img[covered].mean():.3f} vs outside {img[~covered].mean():.3f}")
    assert err < 0.25, "mirror view inconsistent with canvas"
    assert img[covered].mean() > img[~covered].mean() + 0.15, "hidden pattern not found in mirrored region"
    print("[ok] cylindrical mirror")

    print("ALL SMOKE TESTS PASSED")


if __name__ == "__main__":
    main()
