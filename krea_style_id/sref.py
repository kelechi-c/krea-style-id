"""Krea 2 native style-token blocks from Lyra's adapter and the Chameleon Fisher fix.

The adapter consumes the 108 position-less tokens produced by Qwen3-VL for a
256x384 reference image, followed by Krea 2's text fusion and txt_in projection.
It produces a 64-coordinate style code and a [108, 6144] soft-token block that
can be appended after the ordinary prompt tokens.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from huggingface_hub import snapshot_download
from PIL import Image
from transformers import AutoProcessor


PICTURE = (
    "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, spatial "
    "relationships of the objects and background:<|im_end|>\n<|im_start|>user\nPicture 1: "
    "<|vision_start|><|image_pad|><|vision_end|><|im_end|>\n<|im_start|>assistant\n"
)
SELECT_LAYERS = (2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35)
STYLE_SIZE = 540.0


@dataclass
class SrefAdapter:
    basis: np.ndarray  # [64, 108, 6144]
    sd: np.ndarray  # [64]
    encode: np.ndarray  # [64, 108*6144]
    bias: np.ndarray  # [64]
    gram: np.ndarray  # [64, 64]
    processor: AutoProcessor

    @classmethod
    def from_pretrained(cls, repo_id: str = "tensorkelechi/krea2-style-adapter-fix", cache_dir: str = "/home/user/hf_cache"):
        snap = Path(snapshot_download(repo_id, cache_dir=cache_dir))
        space = np.load(snap / "sref_space_variant_clean.npz")
        image = np.load(snap / "sref_image_clean.npz")
        processor = AutoProcessor.from_pretrained("Qwen/Qwen3-VL-4B-Instruct", cache_dir=cache_dir)
        return cls(
            basis=space["basis"].astype(np.float32),
            sd=space["sd"].astype(np.float32),
            encode=image["encode"].astype(np.float32).reshape(64, -1),
            bias=image["bias"].astype(np.float32),
            gram=image["gram"].astype(np.float32),
            processor=processor,
        )

    @torch.no_grad()
    def encode_image(self, pipe, image: Image.Image) -> np.ndarray:
        """Encode a reference image into the cleaned 64-D style coordinates."""
        im = image.convert("RGB").resize((256, 384), Image.Resampling.LANCZOS)
        inputs = self.processor(text=[PICTURE], images=[im], return_tensors="pt")
        inputs = {k: (v.to("cuda") if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}
        outputs = pipe.text_encoder(**inputs, output_hidden_states=True)
        hidden = torch.stack([outputs.hidden_states[i] for i in SELECT_LAYERS], dim=2)
        # Qwen3-VL returns 142 tokens for PICTURE; Lyra's 108-token conditioning
        # slice begins after the 34-token system prefix.
        hidden = hidden[:, -108:]
        fused = pipe.transformer.txt_in(pipe.transformer.text_fusion(hidden, attention_mask=None))
        z = torch.from_numpy(self.encode).to(fused.device, fused.dtype) @ fused[0].reshape(-1)
        return (z.float().cpu().numpy() - self.bias).astype(np.float32)

    def calibrate(self, coords: np.ndarray) -> np.ndarray:
        size = float(np.sqrt(max(coords @ self.gram @ coords, 1e-8)))
        return coords * (STYLE_SIZE / size)

    def block_from_coords(self, coords: np.ndarray, strength: float = 6.0, calibrate: bool = False) -> torch.Tensor:
        z = self.calibrate(coords) if calibrate else coords
        block = strength * np.tensordot(z.astype(np.float32), self.basis, axes=1)
        return torch.from_numpy(block).unsqueeze(0)

    def block_from_image(self, pipe, image: Image.Image, strength: float = 6.0) -> torch.Tensor:
        return self.block_from_coords(self.encode_image(pipe, image), strength=strength, calibrate=True)

    def block_from_code(self, code: int, strength: float = 6.0) -> torch.Tensor:
        coords = np.random.default_rng(code).standard_normal(len(self.sd)).astype(np.float32) * self.sd
        return self.block_from_coords(coords, strength=strength, calibrate=False)
