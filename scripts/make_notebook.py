"""Build notebooks/LookingGlass_Colab.ipynb (run: python scripts/make_notebook.py)."""
import json
import os

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src}


def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src}


nb = {
    "nbformat": 4, "nbformat_minor": 0,
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                 "accelerator": "GPU", "colab": {"provenance": [], "gpuType": "A100"}},
    "cells": [
        md(["# LookingGlass reproduction (CVPR 2025) — Colab\n",
            "Multi-view rectified-flow sampling with Laplacian-pyramid warping on Stable Diffusion 3.5 Medium.\n\n",
            "1. Runtime → Change runtime type → **GPU** (A100 recommended; a T4 needs `cpu_offload=True` and is slow).\n",
            "2. Accept the licence at https://huggingface.co/stabilityai/stable-diffusion-3.5-medium and enter a Hugging Face token below.\n",
            "3. Run all cells. Outputs are written to `results/colab/`."]),
        md(["The repository is **private**. Create a GitHub token with `repo` scope (GitHub → Settings → Developer settings → Personal access tokens → Tokens (classic)), paste it below. It is only used inside this temporary Colab runtime.\n\n",
            "Alternative without a token: download the repository as ZIP on your laptop and upload it with the Files panel on the left."]),
        code(["import getpass\n",
              "tok = getpass.getpass('GitHub token (repo scope): ')\n",
              "!git clone -q https://{tok}@github.com/delalala373/final_project_lookingglass.git\n",
              "%cd final_project_lookingglass\n",
              "!pip -q install -r requirements.txt"]),
        code(["from huggingface_hub import notebook_login\n", "notebook_login()"]),
        code(["import os, sys, torch\n",
              "sys.path.insert(0, '.')\n",
              "from lookingglass import SamplingConfig, SD3Backend, generate, get_view\n",
              "from scripts.generate import parse_view, to_pil\n",
              "backend = SD3Backend.from_pretrained('stabilityai/stable-diffusion-3.5-medium', cpu_offload=False)"]),
        code(["P1, P2 = 'an oil painting of a snowy mountain village', 'an oil painting of an old man'\n",
              "view = parse_view('mirror', 1024, 0)\n",
              "cfg = SamplingConfig(num_steps=28, guidance_scale=4.5, seed=0, log_every=4)\n",
              "res = generate(backend, [P1, P2], [get_view('identity'), view], cfg, size=1024)\n",
              "os.makedirs('results/colab', exist_ok=True)\n",
              "to_pil(res.canonical).save('results/colab/canvas.png')\n",
              "to_pil(res.previews[view.name]).save('results/colab/preview_mirror.png')\n",
              "to_pil(res.views[view.name]).save('results/colab/view2.png')\n",
              "display(to_pil(res.canonical).resize((512, 512)), to_pil(res.previews[view.name]).resize((512, 512)))"]),
        md(["## Other views\n", "`flip_h`, `flip_v`, `rot90`, `135rot`, `jigsaw3`, `mirror:radius=0.18,height=0.22,elevation=40`"]),
        code(["res = generate(backend, ['a pop art of a cat', 'a pop art of a puppy'],\n",
              "               [get_view('identity'), parse_view('135rot', 1024, 0)], cfg, size=1024)\n",
              "to_pil(res.canonical).save('results/colab/canvas_135rot.png')\n",
              "to_pil(res.views['rot135']).save('results/colab/view_135rot.png')\n",
              "display(to_pil(res.canonical).resize((512, 512)), to_pil(res.views['rot135']).resize((512, 512)))"]),
        md(["## Ablation\n", "Same seed, one component switched off per run (C: no pyramid blending, F: no LOD warping, E: no VAE correction)."]),
        code(["for name, kw in {'C_no_pyramid': dict(use_pyramid_blending=False),\n",
              "                 'F_no_lpw': dict(use_lpw=False),\n",
              "                 'E_no_correction': dict(use_correction=False)}.items():\n",
              "    r = generate(backend, [P1, P2], [get_view('identity'), parse_view('mirror', 1024, 0)],\n",
              "                 SamplingConfig(num_steps=28, seed=0, **kw), size=1024, verbose=False)\n",
              "    to_pil(r.canonical).save(f'results/colab/canvas_{name}.png')\n",
              "print('done')"]),
    ],
}
path = os.path.join(ROOT, "notebooks", "LookingGlass_Colab.ipynb")
json.dump(nb, open(path, "w"), indent=1, ensure_ascii=False)
print("wrote", path)
