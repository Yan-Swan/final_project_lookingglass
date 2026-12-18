# lookingglass-repro

Re-implementation of the sampling loop of **LookingGlass: Generative Anamorphoses via Laplacian Pyramid Warping** (Chang et al., CVPR 2025 Oral, [arXiv:2504.08902](https://arxiv.org/abs/2504.08902)) on top of the public `diffusers` Stable Diffusion 3 components.

Input: two text prompts + a view (a mirror, a rotation, a flip ...). Output: **one** canvas image that reads as prompt 1 when viewed directly and as prompt 2 when seen through the view. No model is trained or fine-tuned; only the denoising loop is changed.

> Course project for CS172 Computer Vision I (final project). Status: core algorithm implemented and verified on CPU with a mock model; SD3.5 inference scripts are provided but **the real-model outputs have not been generated yet** (no GPU available when this repository was created). See [Status](#status).

---

## 0. Work completed so far

The project has three parts: **step 1** reproduction, **step 2** ablation / comparison, **step 3** creative extension. Steps 1 and 2 are fully coded and CPU-verified; their GPU runs are pending. Step 3 has not been started.

### Step 1 — Reproduction of LookingGlass

| # | Work done | Files in this repository |
|---|---|---|
| 1.1 | Survey: the paper has no official code; the only public implementation (third-party, 2D views only, no mirror) was read as a reference. Independent implementation on unmodified `diffusers`. | see [References](#7-references) |
| 1.2 | Gaussian / Laplacian pyramid construction and reconstruction; multi-view value-weighted blending | `lookingglass/pyramid.py` |
| 1.3 | Level-of-detail-aware pyramid sampling (`lod = log2 ‖J‖`) used for every warp | `lookingglass/warps.py` (`lpw_sample`, `compute_lod`) |
| 1.4 | Views: `identity`, `flip_h`, `flip_v`, `rot90`, `180rot`, `270rot`, `135rot` (any angle), `jigsaw3`; `get_view` helper (`parse_view` for CLI strings lives in `scripts/generate.py`) | `lookingglass/warps.py` |
| 1.5 | Cylindrical mirror: ray tracing (camera → cylinder → reflection → paper), inverse grid by splatting + nearest-neighbour fill, software scene preview | `lookingglass/mirror.py` |
| 1.6 | Multi-view sampling loop: per-step velocity prediction → one-step clean estimate → VAE round-trip correction → warp to canvas → pyramid blending → warp back → Euler step; masks for partially covered views; `SamplingConfig`, `GenerationResult` | `lookingglass/pipeline.py` (`generate`, `run_step`) |
| 1.7 | SD 3.5 backend (text encoders, DiT, VAE, CFG, sigma schedule) without editing `diffusers` source | `lookingglass/pipeline.py` (`SD3Backend`, `sd3_sigmas`) |
| 1.8 | Deterministic mock model for CPU tests | `lookingglass/mock.py` |
| 1.9 | Unit tests (13 functions / 19 cases) for pyramid, blending, view round-trips, LOD sampling and mirror geometry | `tests/test_core.py`, `pytest.ini` |
| 1.10 | End-to-end smoke test of the full loop on CPU with the mock model | `scripts/smoke_test_cpu.py` |
| 1.11 | Real inference CLI (prompts, view and mirror geometry, steps, guidance, seed, cpu-offload, intermediate dumps) | `scripts/generate.py` |
| 1.12 | Colab notebook and its generator | `notebooks/LookingGlass_Colab.ipynb`, `scripts/make_notebook.py` |
| 1.13 | Packaging: dependencies, gitignore, MIT licence, output folder placeholder | `requirements.txt`, `requirements-dev.txt`, `.gitignore`, `LICENSE`, `results/README.md` |

### Step 2 — Ablation and comparison

| # | Work done | Files in this repository |
|---|---|---|
| 2.1 | Three ablation switches in the sampling configuration: `use_pyramid_blending`, `use_lpw`, `use_correction` | `lookingglass/pipeline.py` (`SamplingConfig`) |
| 2.2 | Matching CLI flags `--no-pyramid`, `--no-lpw`, `--no-correction`, `--steps` | `scripts/generate.py` |
| 2.3 | Batch ablation script: 8 runs with identical prompts / seed / view (A baseline, B steps 12, C no pyramid, E no correction, F no LOD, D × 3 extra prompt pairs); per-run `canvas.png`, `view2.png`, `meta.json` plus a global `summary.json`; `--runs` subset and `--view` options | `scripts/ablation.py` |
| 2.4 | Ablation cell in the Colab notebook (runs C, E, F) | `notebooks/LookingGlass_Colab.ipynb` |

Both steps share the same remaining task: execute `scripts/generate.py` and `scripts/ablation.py` on a GPU (≥ 24 GB VRAM in bf16, or `--cpu-offload` on smaller GPUs) to obtain the real images.

---

## 1. How it works

The base model is a pre-trained latent rectified-flow model (SD 3.5 Medium: text encoders → DiT → VAE). Every denoising step `sigma_i → sigma_{i+1}` does:

| step | operation | where in code |
|---:|---|---|
| 1 | each view `v` predicts a velocity with CFG: `u_v = u_theta(z_v, t, y_v)` | `pipeline.py :: backend.velocity` |
| 2 | one-step clean estimate `z~_v = z_v + (sigma_end − sigma_i) · u_v` | `pipeline.py :: clean_estimate` |
| 3 | decode to pixels, re-encode, residual correction `c_v = z~_v − E(D(z~_v))` | `SD3Backend.decode / encode` |
| 4 | warp view 2 into the canvas frame, blend images and corrections with a Laplacian pyramid (masked where the view is partial) | `pyramid.py :: blend_images`, `warps.py :: to_canonical` |
| 5 | warp the blended result back into every view, encode, add the correction | `warps.py :: from_canonical` |
| 6 | Euler step through the clean estimate `z_v ← z~_v + (sigma_{i+1}/sigma_i)(z_v − z~_v)` | `pipeline.py :: run_step` |

Warping is **level-of-detail aware** (`warps.py :: lpw_sample`): each output pixel is read from the Gaussian-pyramid level whose blur matches the local stretching of the mapping (`lod = log2 ‖J‖`), which avoids aliasing and blur where a mirror squeezes or stretches the canvas.

Views (`warps.py`, `mirror.py`):

| name | canvas ↔ view relation | implementation |
|---|---|---|
| `identity` | none | – |
| `flip_h`, `flip_v`, `rot90`, `180rot`, `270rot` | exact pixel ops | no interpolation |
| `135rot` (any angle) | rotation about the centre, corners uncovered | grid + LOD sampling, NaN mask |
| `jigsaw3` | random permutation of a 3×3 tile grid (Geng et al. 2024) | exact tile shuffle + inverse |
| `mirror` | cylindrical mirror standing on the canvas, seen by a pinhole camera | ray tracing: ray → cylinder side → reflection → paper; inverse grid by splatting + nearest-neighbour fill |

`mirror.render_scene(canvas)` renders what the camera sees (black cap, reflected region, paper around it) for software previews without a physical mirror.

## 2. Repository layout

```
lookingglass/
  pyramid.py     Gaussian / Laplacian pyramid, value-weighted multi-view blending
  warps.py       LOD-aware pyramid sampling, flips / rotations / jigsaw views
  mirror.py      cylindrical-mirror geometry (ray tracing) and scene rendering
  pipeline.py    multi-view sampling loop, SD3Backend (wraps diffusers, no source edits)
  mock.py        tiny deterministic stand-in model for CPU tests
scripts/
  smoke_test_cpu.py   end-to-end run of the loop with the mock model (CPU, seconds)
  generate.py         real inference with SD3.5 (GPU)
  ablation.py         A/B/C/D/E/F runs with identical prompts and seed
  make_notebook.py    rebuilds notebooks/LookingGlass_Colab.ipynb
tests/test_core.py    pytest: pyramid reconstruction, view round-trips, LOD, mirror geometry
notebooks/            Colab notebook
results/              generated images (not committed)
```

## 3. Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
```

CPU-only (tests and smoke test): `pip install torch --index-url https://download.pytorch.org/whl/cpu numpy scipy pillow pytest`.

For real inference, accept the SD3.5 licence on Hugging Face and run `hf auth login`. VRAM: ~24 GB in bf16; add `--cpu-offload` for smaller GPUs.

## 4. Quick start

```bash
# 1. unit tests + end-to-end smoke test on CPU (mock model, ~10 s)
pytest -q
python scripts/smoke_test_cpu.py

# 2. real generation (GPU)
python scripts/generate.py \
  --prompt1 "an oil painting of a snowy mountain village" \
  --prompt2 "an oil painting of an old man" \
  --view mirror --out results/village_oldman

# 3. other views
python scripts/generate.py --prompt1 "a pop art of a cat" --prompt2 "a pop art of a puppy" \
  --view 135rot --out results/cat_puppy

# 4. ablation (A baseline, B steps=12, C no pyramid, E no correction, F no LOD, D extra prompts)
python scripts/ablation.py --out results/ablation
```

Outputs per run: `canvas.png` (print this), `view2.png` (what the view shows), `preview_*.png` (software mirror preview), `meta.json` (arguments and timing).

`--view mirror:radius=0.18,height=0.22,elevation=40,cam_distance=1.0,fov=35` changes the mirror / camera geometry (fractions of the image size; angles in degrees).

Other sampling parameters (`SamplingConfig`, also available as flags): `--levels` (pyramid levels, 5), `--alpha` (0 = plain average, 1 = fully value-weighted blending, 0.5), `--time-travel` (re-noising steps, default off), `--save-intermediate` (dumps every view at every step).

## 5. Ablation switches

| flag | switches off | question answered |
|---|---|---|
| `--no-pyramid` | Laplacian-pyramid blending → plain averaging | does pyramid blending reduce blur / artefacts? |
| `--no-lpw` | LOD-aware warping → bilinear sampling | does LOD matter for strongly stretched views? |
| `--no-correction` | VAE round-trip residual correction | does the VAE round trip shift colours? |
| `--steps 12` | fewer denoising steps | speed / quality trade-off |

`scripts/ablation.py` runs the following groups with identical prompts, seed and view (mirror by default):

| run | change |
|---|---|
| `A_baseline` | full method |
| `B_steps12` | 28 → 12 denoising steps |
| `C_no_pyramid` | `--no-pyramid` |
| `E_no_correction` | `--no-correction` |
| `F_no_lpw` | `--no-lpw` |
| `D_garden_bunny`, `D_cat_puppy`, `D_earth_turtle` | three extra prompt pairs with the full method (applicability) |

```bash
python scripts/ablation.py --out results/ablation            # all 8 runs
python scripts/ablation.py --runs A_baseline C_no_pyramid    # subset
python scripts/ablation.py --view 135rot                      # another view
```

Each run writes `canvas.png`, `view2.png`, `meta.json` (arguments + timing); the script then writes `summary.json` with all runs.

## 6. Status

| item | state |
|---|---|
| Laplacian pyramid + blending | implemented, unit-tested |
| 2D views (flip / rot / jigsaw) | implemented, round-trip tested |
| LOD-aware warping | implemented, tested (identity, magnification, minification) |
| Cylindrical mirror geometry | implemented, tested (coverage, footprint, scene render) |
| Multi-view sampling loop | implemented, verified end-to-end with the mock model |
| SD3.5 inference scripts + Colab | written, **not yet executed on a GPU** |
| Real-model results and ablation images | **pending** (needs a ≥24 GB GPU) |

Differences from the paper / reference code: `time_travel` re-noising is implemented in a simplified form (default off); the mirror view is a pinhole-camera view of a cylinder (the paper also supports conic mirrors and lenses, not included); the inverse mirror grid is built by splatting + nearest-neighbour fill instead of the paper's gradient-based inverse warping.

### Verification done so far (CPU, mock model)

| check | result |
|---|---|
| `pytest -q` (`tests/test_core.py`, 13 functions / 19 cases) | all pass: pyramid reconstruction, value-weighted blending, view round-trips, jigsaw, partial coverage of arbitrary rotations, LOD sampling, mirror geometry and scene render |
| `scripts/smoke_test_cpu.py` (full sampling loop, mock model) | all pass; view-consistency error: `flip_h` / `rot90` 0.000, `135rot` 0.073, `jigsaw4` 0.044, `mirror` 0.143 (mirror region mean brightness 0.368 vs 0.056 outside) |

## 7. References

The paper has no official public code. The only public implementation found is the third-party [Cedric-Perauer/LatentGenerativeAnamorpheses](https://github.com/Cedric-Perauer/LatentGenerativeAnamorpheses) (SD 3.5 + a fork of `diffusers`, 2D views only, no mirror). Its sampling loop and blending code were read as a reference; this repository is an independent implementation on top of unmodified `diffusers`.

- Chang, Sancho, Tang, Gross, Azevedo. *LookingGlass: Generative Anamorphoses via Laplacian Pyramid Warping.* CVPR 2025. arXiv:2504.08902.
- Geng, Park, Owens. *Visual Anagrams: Generating Multi-View Optical Illusions with Diffusion Models.* CVPR 2024.
- Esser et al. *Scaling Rectified Flow Transformers for High-Resolution Image Synthesis* (SD 3). ICML 2024.
- Burt, Adelson. *A Multiresolution Spline With Application to Image Mosaics.* ACM TOG, 1983.
