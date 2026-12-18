"""Multi-view rectified-flow sampling with Laplacian-pyramid view blending.

This is a re-implementation of the sampling loop of
    Chang et al., "LookingGlass: Generative Anamorphoses via Laplacian Pyramid
    Warping", CVPR 2025 (arXiv:2504.08902)
on top of the public ``diffusers`` Stable Diffusion 3 components. The diffusers
source is NOT modified; only the sampling loop is replaced.

Per denoising step (sigma_i -> sigma_{i+1}):

  1. every view v predicts a velocity with CFG            u_v = u_theta(z_v, t, y_v)
  2. one-step clean estimate                              z~_v = z_v + (sigma_end - sigma_i) u_v
  3. decode to pixels, re-encode, residual correction     c_v = z~_v - E(D(z~_v))
  4. warp view 2 into the canonical frame, blend images and corrections
     with a Laplacian pyramid (masked where the view is partial)
  5. warp the blended result back into every view, encode, add correction
  6. Euler step expressed through the clean estimate
         z_v <- z~_v + (sigma_{i+1} / sigma_i) (z_v - z~_v)
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F

from .pyramid import blend_images
from .warps import View, IdentityView

__all__ = ["SamplingConfig", "generate", "sd3_sigmas"]


def sd3_sigmas(num_steps: int, device="cpu") -> torch.Tensor:
    """Uniform sigma schedule of FlowMatchEulerDiscreteScheduler: 1 -> 1/num_steps."""
    return torch.linspace(1.0, 1.0 / num_steps, num_steps, device=device)


@dataclass
class SamplingConfig:
    num_steps: int = 28
    guidance_scale: float = 4.5
    pyramid_levels: int = 5
    blend_alpha: float = 0.5          # 0 = plain average, 1 = value-weighted average
    use_pyramid_blending: bool = True # ablation C: False -> plain averaging
    use_lpw: bool = True              # ablation F: False -> bilinear warping without LOD
    use_correction: bool = True       # ablation E: False -> no VAE round-trip correction
    time_travel: int = 0              # re-noising steps (paper Sec. 4.3); 0 = off
    time_travel_range: Sequence[int] = (20, 80)
    seed: int = 0
    log_every: int = 0


@dataclass
class GenerationResult:
    canonical: torch.Tensor                 # (1, 3, H, W) in [-1, 1]
    views: Dict[str, torch.Tensor]          # each view's own image
    previews: Dict[str, torch.Tensor] = field(default_factory=dict)  # e.g. mirror scene render
    latents: Dict[str, torch.Tensor] = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _soft_mask(mask: torch.Tensor, k: int = 9) -> torch.Tensor:
    if k <= 1:
        return mask
    return F.avg_pool2d(mask, k, stride=1, padding=k // 2)


def _composite(base: torch.Tensor, other: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if mask.shape[-2:] != base.shape[-2:]:
        mask = F.interpolate(mask, size=base.shape[-2:], mode="bilinear", align_corners=False)
    return mask * other + (1 - mask) * base


def _set_levels(views: List[View], levels: int):
    for v in views:
        v.levels = levels


# --------------------------------------------------------------------------- #
# Main loop
# --------------------------------------------------------------------------- @
def generate(backend, prompts: Sequence[str], views: Optional[Sequence[View]] = None,
             config: Optional[SamplingConfig] = None, size: int = 1024,
             negative_prompt: str = "", callback=None, verbose: bool = True) -> GenerationResult:
    """Generate one canvas that reads as ``prompts[i]`` in ``views[i]``.

    backend must expose (see ``SD3Backend`` / ``MockBackend``):
        encode_prompt(prompt, negative_prompt) -> dict(prompt_embeds, negative_prompt_embeds,
                                                       pooled, negative_pooled)
        velocity(latents, sigma, emb) -> velocity tensor (CFG already applied)
        decode(latents) -> image in [-1, 1]
        encode(image)  -> latents (same scaling as the transformer expects)
        device
    """
    cfg = config or SamplingConfig()
    views = list(views) if views is not None else [IdentityView()]
    assert len(views) == len(prompts), "one prompt per view"
    views[0] = IdentityView(levels=views[0].levels) if views[0].name != "identity" else views[0]
    if not cfg.use_lpw:
        _set_levels(views, 1)
    else:
        _set_levels(views, cfg.pyramid_levels)

    dev = backend.device
    if hasattr(backend, "guidance"):
        backend.guidance = cfg.guidance_scale
    g = torch.Generator(device=dev).manual_seed(cfg.seed)
    sigmas = sd3_sigmas(cfg.num_steps, dev)
    sigma_end = sigmas[-1]

    # text conditions (one per view; uncond shared)
    emb = [backend.encode_prompt(p, negative_prompt) for p in prompts]

    # shared initial noise -> every view starts from the same canvas noise
    vae_scale = getattr(backend, "vae_scale_factor", 8)
    ch = getattr(backend, "latent_channels", 16)
    z0 = torch.randn(1, ch, size // vae_scale, size // vae_scale, generator=g, device=dev)
    latents = [z0.clone() for _ in views]

    def clean_estimate(z, u, sigma):
        return z + (sigma_end - sigma) * u

    def to_latent(img):
        return backend.encode(img)

    def run_step(i):
        sigma = sigmas[i]
        t = (sigma * 1000.0)
        cleans, imgs, corrs = [], [], []
        for v_idx, (v, z) in enumerate(zip(views, latents)):
            u = backend.velocity(z, sigma, emb[v_idx])
            zc = clean_estimate(z, u, sigma)
            img = backend.decode(zc)
            if cfg.use_correction:
                corr = zc - to_latent(img)
            else:
                corr = torch.zeros_like(zc)
            cleans.append(zc); imgs.append(img); corrs.append(corr)

        # --- blend in the canonical frame (view 0) ------------------------------
        if len(views) == 1:
            blended_img, blended_corr = imgs[0], corrs[0]
        else:
            blended_img, blended_corr = imgs[0], corrs[0]
            for k in range(1, len(views)):
                img_k = views[k].to_canonical(imgs[k])
                corr_k = views[k].to_canonical(corrs[k])
                m = _soft_mask(views[k].coverage(size, size, dev))
                b_img = blend_images(blended_img, img_k, cfg.pyramid_levels, cfg.blend_alpha,
                                     cfg.use_pyramid_blending)
                b_corr = blend_images(blended_corr, corr_k, cfg.pyramid_levels, cfg.blend_alpha,
                                      cfg.use_pyramid_blending)
                blended_img = _composite(blended_img, b_img, m)
                blended_corr = _composite(blended_corr, b_corr, m)

        # --- back to each view --------------------------------------------------
        new_clean = []
        for k, v in enumerate(views):
            if k == 0:
                img_k, corr_k = blended_img, blended_corr
            else:
                img_k = v.from_canonical(blended_img)
                corr_k = v.from_canonical(blended_corr)
                # pixels of the view not covered by the canvas keep the view's own prediction
                img_k = torch.where(torch.isnan(img_k), imgs[k], img_k)
                corr_k = torch.where(torch.isnan(corr_k), corrs[k], corr_k)
            new_clean.append(to_latent(img_k) + corr_k)

        sigma_next = sigmas[i + 1] if i + 1 < len(sigmas) else torch.zeros_like(sigma)
        for k in range(len(views)):
            if sigma > 1e-6:
                latents[k] = new_clean[k] + (sigma_next / sigma) * (latents[k] - new_clean[k])
            else:
                latents[k] = new_clean[k]
        return new_clean

    tt_start = int(cfg.num_steps * cfg.time_travel_range[0] / 100)
    tt_end = int(cfg.num_steps * cfg.time_travel_range[1] / 100)
    i = 0
    while i < cfg.num_steps:
        clean = run_step(i)
        if cfg.time_travel > 0 and i in range(tt_start, tt_end) and i >= cfg.time_travel:
            # re-noise the blended clean estimate back k steps and denoise again
            k = cfg.time_travel
            sigma_back = sigmas[i - k]
            noise = torch.randn_like(latents[0], generator=g)
            latents = [(1 - sigma_back) * c + sigma_back * noise for c in clean]
            for j in range(i - k, i + 1):
                run_step(j)
        if verbose and cfg.log_every and i % cfg.log_every == 0:
            print(f"step {i + 1}/{cfg.num_steps}  sigma={sigmas[i]:.3f}")
        if callback is not None:
            callback(i, {v.name: backend.decode(latents[k]) for k, v in enumerate(views)})
        i += 1

    out_views = {v.name: backend.decode(z) for v, z in zip(views, latents)}
    canonical = out_views[views[0].name]
    previews = {v.name: v.render_scene(canonical) for v in views if v.name != "identity"}
    return GenerationResult(canonical=canonical, views=out_views, previews=previews,
                            latents={v.name: z for v, z in zip(views, latents)})


# --------------------------------------------------------------------------- #
# Diffusers SD3 backend
# --------------------------------------------------------------------------- #
class SD3Backend:
    """Wraps a ``diffusers.StableDiffusion3Pipeline`` without modifying its code."""

    def __init__(self, pipe, dtype=torch.bfloat16):
        self.pipe = pipe
        self.dtype = dtype
        self.device = pipe.device
        self.vae_scale_factor = 8
        self.guidance = 4.5
        self.latent_channels = pipe.transformer.config.in_channels // 4

    @staticmethod
    def from_pretrained(model_id: str = "stabilityai/stable-diffusion-3.5-medium",
                        dtype=torch.bfloat16, device: str = "cuda", cpu_offload: bool = False):
        from diffusers import StableDiffusion3Pipeline
        pipe = StableDiffusion3Pipeline.from_pretrained(model_id, torch_dtype=dtype)
        if cpu_offload:
            pipe.enable_model_cpu_offload()
        else:
            pipe.to(device)
        return SD3Backend(pipe, dtype)

    def encode_prompt(self, prompt: str, negative_prompt: str = ""):
        p = self.pipe
        emb, neg, pooled, neg_pooled = p.encode_prompt(
            prompt=prompt, prompt_2=None, prompt_3=None, negative_prompt=negative_prompt,
            device=self.device, num_images_per_prompt=1, max_sequence_length=256)
        return dict(prompt_embeds=emb, negative_prompt_embeds=neg, pooled=pooled, negative_pooled=neg_pooled)

    def velocity(self, latents, sigma, emb):
        p = self.pipe
        inp = torch.cat([latents] * 2)
        enc = torch.cat([emb["negative_prompt_embeds"], emb["prompt_embeds"]])
        pooled = torch.cat([emb["negative_pooled"], emb["pooled"]])
        t = (sigma * 1000.0).expand(inp.shape[0]).to(inp.dtype)
        pred = p.transformer(hidden_states=inp, timestep=t, encoder_hidden_states=enc,
                             pooled_projections=pooled, return_dict=False)[0]
        u, c = pred.chunk(2)
        return u + self.guidance * (c - u)

    def decode(self, latents):
        vae = self.pipe.vae
        z = (latents / vae.config.scaling_factor) + vae.config.shift_factor
        return vae.decode(z.to(self.dtype), return_dict=False)[0].float()

    def encode(self, image):
        vae = self.pipe.vae
        post = vae.encode(image.to(self.dtype)).latent_dist.mode()
        return ((post - vae.config.shift_factor) * vae.config.scaling_factor).float()

