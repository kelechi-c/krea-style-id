"""Evaluation helpers for content preservation, style fidelity, and positional leakage."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import lpips
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.stats import wasserstein_distance


@dataclass
class MetricOutputs:
    lpips_content: float
    clip_content: float
    clip_style: float
    color_wdist_style: float
    psnr_content: float


class StyleTransferMetrics:
    """Lazy-loaded LPIPS + CLIP metric bundle shared across a benchmark run."""

    def __init__(self, device: str = "cuda", use_clip: bool = True):
        self.device = device
        self.lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
        self.clip_model = None
        self.clip_preprocess = None
        if use_clip:
            import open_clip

            self.clip_model, _, self.clip_preprocess = open_clip.create_model_and_transforms(
                "ViT-B-32", pretrained="laion2b_s34b_b79k"
            )
            self.clip_model = self.clip_model.to(device).eval()

    @torch.no_grad()
    def clip_embedding(self, image: Image.Image) -> torch.Tensor:
        if self.clip_model is None:
            raise RuntimeError("CLIP was not enabled")
        tensor = self.clip_preprocess(image.convert("RGB")).unsqueeze(0).to(self.device)
        return F.normalize(self.clip_model.encode_image(tensor).float(), dim=-1)

    def lpips(self, a: Image.Image, b: Image.Image, size: tuple[int, int] = (512, 512)) -> float:
        aa = np.asarray(a.convert("RGB").resize(size)).astype(np.float32) / 127.5 - 1.0
        bb = np.asarray(b.convert("RGB").resize(size)).astype(np.float32) / 127.5 - 1.0
        ta = torch.from_numpy(aa).permute(2, 0, 1).unsqueeze(0).to(self.device)
        tb = torch.from_numpy(bb).permute(2, 0, 1).unsqueeze(0).to(self.device)
        return float(self.lpips_fn(ta, tb).item())

    @staticmethod
    def psnr(a: Image.Image, b: Image.Image, size: tuple[int, int] = (512, 512)) -> float:
        aa = np.asarray(a.convert("RGB").resize(size)).astype(np.float32) / 255.0
        bb = np.asarray(b.convert("RGB").resize(size)).astype(np.float32) / 255.0
        return float(-10.0 * math.log10(np.mean((aa - bb) ** 2) + 1e-10))

    @staticmethod
    def color_wasserstein(a: Image.Image, b: Image.Image, size: tuple[int, int] = (256, 256)) -> float:
        aa = np.asarray(a.convert("RGB").resize(size)).astype(np.float32) / 255.0
        bb = np.asarray(b.convert("RGB").resize(size)).astype(np.float32) / 255.0
        return float(np.mean([
            wasserstein_distance(aa[..., c].ravel(), bb[..., c].ravel()) for c in range(3)
        ]))

    def evaluate(
        self,
        output: Image.Image,
        content: Image.Image,
        style: Image.Image,
        size: tuple[int, int] = (512, 512),
        clip_content: Optional[torch.Tensor] = None,
        clip_style: Optional[torch.Tensor] = None,
    ) -> MetricOutputs:
        if self.clip_model is not None:
            clip_content = self.clip_embedding(content) if clip_content is None else clip_content
            clip_style = self.clip_embedding(style) if clip_style is None else clip_style
            clip_output = self.clip_embedding(output)
            clip_content_score = float((clip_output @ clip_content.T).item())
            clip_style_score = float((clip_output @ clip_style.T).item())
        else:
            clip_content_score = float("nan")
            clip_style_score = float("nan")
        return MetricOutputs(
            lpips_content=self.lpips(output, content, size=size),
            clip_content=clip_content_score,
            clip_style=clip_style_score,
            color_wdist_style=self.color_wasserstein(output, style),
            psnr_content=self.psnr(output, content, size=size),
        )


def top_bottom_swap(image: Image.Image) -> Image.Image:
    """Grid-aligned top/bottom swap used by the StyleID++ permutation test."""
    im = image.convert("RGB")
    w, h = im.size
    arr = np.asarray(im)
    return Image.fromarray(np.concatenate([arr[h // 2:], arr[: h // 2]], axis=0))
