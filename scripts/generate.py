"""Generate an ambiguous image with Stable Diffusion 3.5 (GPU required).

Examples
--------
# canvas reads "a snowy mountain village"; the same canvas seen through a cylindrical
# mirror reads "an old man"
python scripts/generate.py --prompt1 "an oil painting of a snowy mountain village" \
    --prompt2 "an oil painting of an old man" --view mirror --out results/village_oldman

# canvas reads A, rotated by 135 degrees reads B
python scripts/generate.py --prompt1 "a pop art of a cat" --prompt2 "a pop art of a puppy" \
    --view 135rot --out results/cat_puppy

Requires accepting the SD3.5 licence on Hugging Face and `hf auth login`.
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lookingglass import SamplingConfig, SD3Backend, generate, get_view  # noqa: E402


def to_pil(t):
    from PIL import Image
    x = ((t[0].clamp(-1, 1) + 1) * 127.5).byte().permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(x)


def parse_view(spec: str, size: int, seed: int):
    """'mirror' | 'mirror:radius=0.18,height=0.22,elevation=40' | flip_h | rot90 | 135rot | jigsaw3"""
    if spec.startswith("mirror"):
        from lookingglass.mirror import CylindricalMirrorView
        kw = {}
        if ":" in spec:
            for kv in spec.split(":", 1)[1].split(","):
                k, v = kv.split("=")
                kw[k] = float(v) * (size if k in ("radius", "height", "cam_distance") else 1)
        return CylindricalMirrorView(size=size, **kw)
    return get_view(spec, size=size, seed=seed)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompt1", required=True, help="what the canvas shows when viewed directly")
    ap.add_argument("--prompt2", required=True, help="what the canvas shows through the view")
    ap.add_argument("--view", default="mirror", help="view for prompt2 (see module docstring)")
    ap.add_argument("--model", default="stabilityai/stable-diffusion-3.5-medium")
    ap.add_argument("--out", default="results/run")
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=28)
    ap.add_argument("--guidance", type=float, default=4.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--levels", type=int, default=5, help="Laplacian pyramid levels")
    ap.add_argument("--alpha", type=float, default=0.5, help="0 = plain average, 1 = value-weighted")
    ap.add_argument("--no-pyramid", action="store_true", help="ablation: plain averaging instead of pyramid blending")
    ap.add_argument("--no-lpw", action="store_true", help="ablation: bilinear warping without LOD")
    ap.add_argument("--no-correction", action="store_true", help="ablation: no VAE round-trip correction")
    ap.add_argument("--time-travel", type=int, default=0)
    ap.add_argument("--cpu-offload", action="store_true", help="for GPUs with < 24 GB VRAM")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--save-intermediate", action="store_true")
    args = ap.parse_args()

    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    os.makedirs(args.out, exist_ok=True)

    backend = SD3Backend.from_pretrained(args.model, dtype=dtype, cpu_offload=args.cpu_offload)
    views = [get_view("identity"), parse_view(args.view, args.size, args.seed)]
    cfg = SamplingConfig(num_steps=args.steps, guidance_scale=args.guidance, pyramid_levels=args.levels,
                         blend_alpha=args.alpha, use_pyramid_blending=not args.no_pyramid,
                         use_lpw=not args.no_lpw, use_correction=not args.no_correction,
                         time_travel=args.time_travel, seed=args.seed, log_every=4)

    if args.save_intermediate:
        os.makedirs(f"{args.out}/steps", exist_ok=True)

        def cb(i, imgs):
            to_pil(imgs["identity"]).save(f"{args.out}/steps/canvas_{i:03d}.png")
    else:
        cb = None

    t0 = time.time()
    res = generate(backend, [args.prompt1, args.prompt2], views, cfg, size=args.size, callback=cb)
    dt = time.time() - t0

    to_pil(res.canonical).save(f"{args.out}/canvas.png")
    name = views[1].name
    to_pil(res.views[name]).save(f"{args.out}/view2.png")
    for k, im in res.previews.items():
        to_pil(im).save(f"{args.out}/preview_{k}.png")
    meta = dict(vars(args), view=name, seconds=round(dt, 1),
                seconds_per_step=round(dt / args.steps, 2))
    with open(f"{args.out}/meta.json", "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"done in {dt:.1f}s -> {args.out}/canvas.png")


if __name__ == "__main__":
    main()
