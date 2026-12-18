"""Ablation study: same prompts / seed, one component switched off per run.

Runs (defaults):
  A baseline        : full method
  B steps12         : 12 denoising steps instead of 28
  C no_pyramid      : plain averaging instead of Laplacian-pyramid blending
  E no_correction   : no VAE round-trip residual correction
  F no_lpw          : bilinear warping without level-of-detail sampling
  D prompts         : 3 extra prompt pairs with the full method (applicability)

Usage:
  python scripts/ablation.py --out results/ablation --size 1024
  python scripts/ablation.py --runs A C --view 135rot
Writes one folder per run with canvas.png / view2.png / meta.json and a summary.json.
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
GEN = os.path.join(HERE, "generate.py")

PROMPTS = {
    "village_oldman": ("an oil painting of a snowy mountain village", "an oil painting of an old man"),
    "garden_bunny": ("a watercolor painting of a botanical garden", "a watercolor painting of a bunny"),
    "cat_puppy": ("a pop art of a cat", "a pop art of a puppy"),
    "earth_turtle": ("a satellite view of the Earth", "a turtle"),
}
RUNS = {
    "A_baseline": [],
    "B_steps12": ["--steps", "12"],
    "C_no_pyramid": ["--no-pyramid"],
    "E_no_correction": ["--no-correction"],
    "F_no_lpw": ["--no-lpw"],
    "D_garden_bunny": ["--prompt1", PROMPTS["garden_bunny"][0], "--prompt2", PROMPTS["garden_bunny"][1]],
    "D_cat_puppy": ["--prompt1", PROMPTS["cat_puppy"][0], "--prompt2", PROMPTS["cat_puppy"][1]],
    "D_earth_turtle": ["--prompt1", PROMPTS["earth_turtle"][0], "--prompt2", PROMPTS["earth_turtle"][1]],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/ablation")
    ap.add_argument("--view", default="mirror")
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=28)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--runs", nargs="*", default=list(RUNS), choices=list(RUNS))
    ap.add_argument("--prompt1", default=PROMPTS["village_oldman"][0])
    ap.add_argument("--prompt2", default=PROMPTS["village_oldman"][1])
    ap.add_argument("--extra", default="", help="extra args forwarded to generate.py")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    summary = {}
    for run in args.runs:
        extra = RUNS[run]
        cmd = [sys.executable, GEN, "--view", args.view, "--size", str(args.size), "--steps", str(args.steps),
               "--seed", str(args.seed), "--out", os.path.join(args.out, run),
               "--prompt1", args.prompt1, "--prompt2", args.prompt2, *extra, *args.extra.split()]
        print(">>", " ".join(cmd))
        subprocess.run(cmd, check=True)
        with open(os.path.join(args.out, run, "meta.json")) as f:
            summary[run] = json.load(f)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("summary ->", os.path.join(args.out, "summary.json"))


if __name__ == "__main__":
    main()
