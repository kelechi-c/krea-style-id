"""Loader for Krea 2 Turbo (supports both Diffusers-key and native Krea-2-key checkpoints)."""

from __future__ import annotations

import glob
import json
import os
import re
from pathlib import Path
from typing import Tuple

import torch
from diffusers import AutoencoderKLQwenImage, FlowMatchEulerDiscreteScheduler, Krea2Pipeline
from diffusers.models.transformers import Krea2Transformer2DModel
from huggingface_hub import snapshot_download
from PIL import Image
from safetensors.torch import load_file
from transformers import AutoTokenizer, Qwen3VLForConditionalGeneration


DEFAULT_REPO_ID = "CalamitousFelicitousness/Krea-2-Turbo-Diffusers"


def _remap_krea2_key(key: str) -> str | None:
    """Map an original krea-ai/krea-2 state_dict key to diffusers Krea2Transformer2DModel."""
    if key in ("last.down.weight", "last.up.weight"):
        return None
    direct = {
        "first.weight": "img_in.weight",
        "first.bias": "img_in.bias",
        "tmlp.0.weight": "time_embed.linear_1.weight",
        "tmlp.0.bias": "time_embed.linear_1.bias",
        "tmlp.2.weight": "time_embed.linear_2.weight",
        "tmlp.2.bias": "time_embed.linear_2.bias",
        "tproj.1.weight": "time_mod_proj.weight",
        "tproj.1.bias": "time_mod_proj.bias",
        "txtmlp.0.scale": "txt_in.norm.weight",
        "txtmlp.1.weight": "txt_in.linear_1.weight",
        "txtmlp.1.bias": "txt_in.linear_1.bias",
        "txtmlp.3.weight": "txt_in.linear_2.weight",
        "txtmlp.3.bias": "txt_in.linear_2.bias",
        "txtfusion.projector.weight": "text_fusion.projector.weight",
        "last.norm.scale": "final_layer.norm.weight",
        "last.modulation.lin": "final_layer.scale_shift_table",
        "last.linear.weight": "final_layer.linear.weight",
        "last.linear.bias": "final_layer.linear.bias",
    }
    if key in direct:
        return direct[key]

    def _remap_block_suffix(suffix: str) -> str:
        table = {
            "mod.lin": "scale_shift_table",
            "prenorm.scale": "norm1.weight",
            "postnorm.scale": "norm2.weight",
            "attn.wq.weight": "attn.to_q.weight",
            "attn.wk.weight": "attn.to_k.weight",
            "attn.wv.weight": "attn.to_v.weight",
            "attn.gate.weight": "attn.to_gate.weight",
            "attn.wo.weight": "attn.to_out.0.weight",
            "attn.qknorm.qnorm.scale": "attn.norm_q.weight",
            "attn.qknorm.knorm.scale": "attn.norm_k.weight",
            "mlp.gate.weight": "ff.gate.weight",
            "mlp.up.weight": "ff.up.weight",
            "mlp.down.weight": "ff.down.weight",
        }
        if suffix not in table:
            raise KeyError(f"Unmapped Krea2 block suffix: {suffix}")
        return table[suffix]

    m = re.match(r"^blocks\.(\d+)\.(.+)$", key)
    if m:
        return f"transformer_blocks.{m.group(1)}.{_remap_block_suffix(m.group(2))}"

    m = re.match(r"^txtfusion\.(layerwise_blocks|refiner_blocks)\.(\d+)\.(.+)$", key)
    if m:
        return f"text_fusion.{m.group(1)}.{m.group(2)}.{_remap_block_suffix(m.group(3))}"

    raise KeyError(f"Unmapped Krea2 key: {key}")


def _load_transformer_with_remap(
    transformer_dir: str,
    dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
) -> Krea2Transformer2DModel:
    cfg = json.load(open(os.path.join(transformer_dir, "config.json")))
    # Check whether shard keys are native Krea-2 or Diffusers format
    shards = sorted(glob.glob(os.path.join(transformer_dir, "*.safetensors")))
    if not shards:
        raise FileNotFoundError(f"No .safetensors files in {transformer_dir}")

    first_sd = load_file(shards[0], device="cpu")
    is_native_krea = any(k.startswith(("blocks.", "first.", "txtfusion.")) for k in first_sd.keys())

    if not is_native_krea:
        return Krea2Transformer2DModel.from_pretrained(transformer_dir, dtype=dtype).to(device)

    with torch.device("meta"):
        model = Krea2Transformer2DModel.from_config(cfg)

    fp32_substrings = ("norm.weight", "norm1.weight", "norm2.weight", "norm_q.weight", "norm_k.weight")
    remapped: dict[str, torch.Tensor] = {}
    for shard in shards:
        sd = first_sd if shard == shards[0] else load_file(shard, device="cpu")
        for k, v in sd.items():
            new_k = _remap_krea2_key(k)
            if new_k is None:
                continue
            if new_k.endswith("transformer_blocks." + new_k.split(".")[1] + ".scale_shift_table") if new_k.startswith("transformer_blocks.") else False:
                if v.ndim == 1:
                    v = v.view(6, -1)
            target_dtype = torch.float32 if any(s in new_k for s in fp32_substrings) else dtype
            remapped[new_k] = v.to(dtype=target_dtype)

    missing, unexpected = model.load_state_dict(remapped, strict=True, assign=True)
    assert not missing and not unexpected, f"Missing={missing}, Unexpected={unexpected}"
    model = model.to(device=device).eval().requires_grad_(False)
    return model


def load_krea2_turbo(
    repo_id: str = DEFAULT_REPO_ID,
    cache_dir: str = "/home/user/hf_cache",
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> Krea2Pipeline:
    """Load Krea 2 Turbo into a diffusers Krea2Pipeline with exact weight mapping."""
    snap = snapshot_download(repo_id, cache_dir=cache_dir)
    transformer = _load_transformer_with_remap(
        os.path.join(snap, "transformer"), dtype=dtype, device=device
    )
    vae = AutoencoderKLQwenImage.from_pretrained(
        os.path.join(snap, "vae"), dtype=dtype
    ).to(device).eval().requires_grad_(False)
    text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(
        os.path.join(snap, "text_encoder"), dtype=dtype
    ).to(device).eval().requires_grad_(False)
    tokenizer = AutoTokenizer.from_pretrained(os.path.join(snap, "tokenizer"))
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        os.path.join(snap, "scheduler")
    )
    pipe = Krea2Pipeline(
        scheduler=scheduler,
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        transformer=transformer,
    )
    return pipe


@torch.no_grad()
def encode_image_latents(
    pipe: Krea2Pipeline,
    image: Image.Image,
    height: int = 1024,
    width: int = 1024,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> Tuple[torch.Tensor, Tuple[int, int]]:
    """Encode a PIL RGB image to normalized Krea 2 patchified latent tokens.

    Returns:
        tokens: (1, H_p * W_p, C * patch^2) tensor in `dtype`.
        grid_hw: (H_p, W_p) patch grid dimensions.
    """
    img = image.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
    import numpy as np

    arr = torch.from_numpy(np.array(img)).float() / 127.5 - 1.0  # [-1, 1]
    x = arr.permute(2, 0, 1).unsqueeze(0).unsqueeze(2).to(device=device, dtype=dtype)  # (1, 3, 1, H, W)
    lat = pipe.vae.encode(x).latent_dist.mean  # (1, 16, 1, H/8, W/8)
    mean = torch.tensor(pipe.vae.config.latents_mean, device=device, dtype=lat.dtype).view(1, -1, 1, 1, 1)
    std = torch.tensor(pipe.vae.config.latents_std, device=device, dtype=lat.dtype).view(1, -1, 1, 1, 1)
    lat = ((lat - mean) / std).squeeze(2)  # (1, 16, H/8, W/8)

    patch = pipe.transformer.config.patch_size if hasattr(pipe.transformer.config, "patch_size") else 2
    b, c, h, w = lat.shape
    hp, wp = h // patch, w // patch
    tokens = lat.view(b, c, hp, patch, wp, patch).permute(0, 2, 4, 1, 3, 5).reshape(b, hp * wp, c * patch * patch)
    return tokens.to(dtype), (hp, wp)


@torch.no_grad()
def decode_image_latents(
    pipe: Krea2Pipeline,
    tokens: torch.Tensor,
    grid_hw: Tuple[int, int],
) -> Image.Image:
    """Unpatchify Krea 2 tokens and decode via Qwen-Image VAE to a PIL RGB image."""
    hp, wp = grid_hw
    patch = pipe.transformer.config.patch_size if hasattr(pipe.transformer.config, "patch_size") else 2
    b = tokens.shape[0]
    c = tokens.shape[-1] // (patch * patch)
    lat = tokens.view(b, hp, wp, c, patch, patch).permute(0, 3, 1, 4, 2, 5).reshape(b, c, hp * patch, wp * patch)
    lat = lat.unsqueeze(2).to(dtype=pipe.vae.dtype)
    mean = torch.tensor(pipe.vae.config.latents_mean, device=lat.device, dtype=lat.dtype).view(1, -1, 1, 1, 1)
    std = torch.tensor(pipe.vae.config.latents_std, device=lat.device, dtype=lat.dtype).view(1, -1, 1, 1, 1)
    lat = lat * std + mean
    img = pipe.vae.decode(lat).sample.squeeze(2)  # (B, 3, H, W)
    img = (img.float().clamp(-1, 1) * 0.5 + 0.5).mul(255.0).round().byte()
    arr = img[0].permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(arr)
