"""A tiny deterministic stand-in for SD3 so the sampling loop can be tested on CPU.

The mock transformer receives the text embedding and returns a velocity that pulls
the current latent toward a fixed pattern identified by the prompt tag. The mock VAE
is an 8x average-pool encoder and a bilinear decoder. Nothing here is a real
generative model; it only validates shapes, masking, blending and bookkeeping.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

__all__ = ["MockBackend"]


def _pattern(tag: int, c: int, h: int, w: int, device) -> torch.Tensor:
    ys, xs = torch.meshgrid(torch.linspace(0, 1, h), torch.linspace(0, 1, w), indexing="ij")
    if tag == 0:      # vertical stripes
        p = torch.sin(xs * 12 * 3.1416)
    elif tag == 1:    # flat bright (easy to detect after a perspective warp)
        p = torch.ones_like(xs)
    elif tag == 2:    # checkerboard
        p = torch.sign(torch.sin(xs * 8 * 3.1416) * torch.sin(ys * 8 * 3.1416))
    else:             # radial rings
        p = torch.sin(torch.sqrt((xs - 0.5) ** 2 + (ys - 0.5) ** 2) * 40)
    p = p[None, None].expand(1, c, h, w).to(device)
    return p * 0.8


class MockBackend:
    vae_scale_factor = 8
    latent_channels = 3
    guidance = 0.0

    def __init__(self, device: str = "cpu"):
        self.device = torch.device(device)

    def encode_prompt(self, prompt: str, negative_prompt: str = ""):
        tag = {"a": 0, "b": 1, "c": 2, "d": 3}.get(prompt.strip().lower()[:1], 0)
        e = torch.zeros(1, 4, 8, device=self.device)
        e[0, 0] = float(tag)
        return dict(prompt_embeds=e, negative_prompt_embeds=torch.zeros_like(e),
                    pooled=torch.zeros(1, 8, device=self.device), negative_pooled=torch.zeros(1, 8, device=self.device))

    def velocity(self, latents, sigma, emb):
        tag = int(round(float(emb["prompt_embeds"][0, 0, 0])))
        c, h, w = latents.shape[1:]
        target = _pattern(tag, c, h, w, self.device)
        sigma = max(float(sigma), 1e-3)
        return (latents - target) / sigma

    def decode(self, latents):
        img = latents[:, :3]
        return F.interpolate(img, scale_factor=8, mode="bilinear", align_corners=False)

    def encode(self, image):
        return F.avg_pool2d(image, 8)
