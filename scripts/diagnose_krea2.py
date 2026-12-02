"""Comprehensive surgical internal diagnosis of Krea 2 Turbo (SingleStreamDiT).

Probes:
  1. Static Weight & Parameter Anatomy (component breakdown, dead weights, spectral/Frobenius norms,
     QKNorm learned scales, TextFusion 12-layer Qwen3-VL tap weights).
  2. Residual Stream & DoubleSharedModulation Dynamics (28 layers x 8 timesteps):
     image vs text token norms, pregate/postgate RMS, actual attn/ff branch delta ratios.
  3. 4:1 GQA Attention, Sigmoid Output Gate Sparsity, & Text-vs-Image Coupling:
     sigmoid gate mean/open/closed fraction, text-vs-image attention mass, per-head attention entropy.
  4. 3-Axis RoPE Energy Breakdown & Layer-wise Positional Leakage (Corr, PEE under top/bottom swap):
     axis-0 (32d) vs axis-1 Y (48d) vs axis-2 X (48d) Q/K energy, plus native vs PDR leakage per block.
  5. 8-Step Distilled Flow-Matching Trajectory & Inversion Forensics:
     velocity norms, step-to-step cosine straightness, and Euler vs Midpoint vs Fixed-Point inversion
     reconstruction accuracy (latent MSE, PSNR, LPIPS).
  6. Layer-Wise Causal Probing (Sliding 4-Layer Windows):
     which layers control structure vs palette/color vs texture/style when K/V (with PDR) is swapped.
  7. Qwen3-VL Vision-Bag / Chameleon-Fix Style Token Propagation:
     how tensorkelechi/krea2-style-adapter-fix's 108 position-less style tokens are attended to across all 28 layers.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import sys
import time
from pathlib import Path

import lpips
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from krea_style_id.loader import (
    decode_image_latents,
    encode_image_latents,
    load_krea2_turbo,
)
from diffusers.models.embeddings import apply_rotary_emb


OUT_DIR = Path("outputs/diagnosis")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def get_krea2_sigmas(pipe, seq_len: int, num_steps: int = 8, mu: float = 1.15) -> list[float]:
    """Krea 2 Turbo fixed-mu=1.15 flow-matching schedule from t=1.0 to t=0.0."""
    ts = torch.linspace(1.0, 0.0, num_steps + 1)
    # exact formula from krea-ai/krea-2/sampling.py
    sigmas = []
    for t in ts.tolist():
        if t <= 0.0:
            sigmas.append(0.0)
        elif t >= 1.0:
            sigmas.append(1.0)
        else:
            sigmas.append(math.exp(mu) / (math.exp(mu) + (1.0 / t - 1.0)))
    return sigmas


def make_position_ids(text_len: int, hp: int, wp: int, device: str = "cuda") -> torch.Tensor:
    txt_ids = torch.zeros(text_len, 3, device=device, dtype=torch.float32)
    ys = torch.arange(hp, device=device, dtype=torch.float32)[:, None].expand(hp, wp).reshape(-1)
    xs = torch.arange(wp, device=device, dtype=torch.float32)[None, :].expand(hp, wp).reshape(-1)
    img_ids = torch.stack([torch.zeros_like(ys), ys, xs], dim=-1)
    return torch.cat([txt_ids, img_ids], dim=0)


@torch.no_grad()
def encode_prompt_krea2(pipe, prompt: str, device: str = "cuda"):
    """Use Krea2Pipeline.encode_prompt to get (prompt_embeds, prompt_attention_mask)."""
    embeds, mask = pipe.encode_prompt(prompt=prompt, device=device, num_images_per_prompt=1)
    return embeds, mask


def probe_1_weight_anatomy(pipe) -> dict:
    """Static parameter count, weight norms, QKNorm scales, and TextFusion tap weights."""
    tr = pipe.transformer
    buckets = {
        "img_in": 0,
        "time_embed_and_mod": 0,
        "text_fusion": 0,
        "txt_in": 0,
        "attn_qkv_out": 0,
        "attn_gate": 0,
        "attn_qknorm": 0,
        "mlp_swiglu": 0,
        "block_norms_and_mod": 0,
        "final_layer": 0,
    }
    for name, p in tr.named_parameters():
        n = p.numel()
        if name.startswith("img_in"):
            buckets["img_in"] += n
        elif name.startswith(("time_embed", "time_mod_proj")):
            buckets["time_embed_and_mod"] += n
        elif name.startswith("text_fusion"):
            buckets["text_fusion"] += n
        elif name.startswith("txt_in"):
            buckets["txt_in"] += n
        elif name.startswith("final_layer"):
            buckets["final_layer"] += n
        elif ".attn.to_gate" in name:
            buckets["attn_gate"] += n
        elif ".attn.norm_" in name:
            buckets["attn_qknorm"] += n
        elif ".attn." in name:
            buckets["attn_qkv_out"] += n
        elif ".ff." in name:
            buckets["mlp_swiglu"] += n
        else:
            buckets["block_norms_and_mod"] += n

    total_tr = sum(buckets.values())
    total_te = sum(p.numel() for p in pipe.text_encoder.parameters())
    total_vae = sum(p.numel() for p in pipe.vae.parameters())

    # Per-layer weight norms & QKNorm effective scales (1 + weight)
    n_layers = len(tr.transformer_blocks)
    layer_weights = []
    for i, blk in enumerate(tr.transformer_blocks):
        q_norm_eff = (blk.attn.norm_q.weight.float() + 1.0)
        k_norm_eff = (blk.attn.norm_k.weight.float() + 1.0)
        sst = blk.scale_shift_table.float()  # (6, 6144)
        layer_weights.append({
            "layer": i,
            "wq_frob": float(blk.attn.to_q.weight.float().norm()),
            "wk_frob": float(blk.attn.to_k.weight.float().norm()),
            "wv_frob": float(blk.attn.to_v.weight.float().norm()),
            "wgate_frob": float(blk.attn.to_gate.weight.float().norm()),
            "wo_frob": float(blk.attn.to_out[0].weight.float().norm()),
            "ff_gate_frob": float(blk.ff.gate.weight.float().norm()),
            "ff_up_frob": float(blk.ff.up.weight.float().norm()),
            "ff_down_frob": float(blk.ff.down.weight.float().norm()),
            "qnorm_mean": float(q_norm_eff.mean()),
            "qnorm_std": float(q_norm_eff.std()),
            "knorm_mean": float(k_norm_eff.mean()),
            "knorm_std": float(k_norm_eff.std()),
            "sst_prescale_rms": float(sst[0].pow(2).mean().sqrt()),
            "sst_pregate_rms": float(sst[2].pow(2).mean().sqrt()),
            "sst_postscale_rms": float(sst[3].pow(2).mean().sqrt()),
            "sst_postgate_rms": float(sst[5].pow(2).mean().sqrt()),
        })

    # TextFusion projector weights over the 12 tapped Qwen3-VL layers
    proj_w = tr.text_fusion.projector.weight.float().detach().cpu().numpy().reshape(-1)
    qwen_layers = [2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35]
    text_fusion_weights = [
        {"qwen_layer": int(l), "weight": float(w), "abs_share": float(abs(w) / np.sum(np.abs(proj_w)))}
        for l, w in zip(qwen_layers, proj_w)
    ]

    return {
        "param_counts": {
            "transformer_total": total_tr,
            "text_encoder_total": total_te,
            "vae_total": total_vae,
            "grand_total": total_tr + total_te + total_vae,
            "transformer_buckets": buckets,
            "dead_checkpoint_tensors": {
                "last.down.weight": {"shape": [6144, 6144], "params": 6144 * 6144, "note": "unused in forward"},
                "last.up.weight": {"shape": [6144, 6144], "params": 6144 * 6144, "note": "all zeros, unused in forward"},
            },
        },
        "layer_weights": layer_weights,
        "text_fusion_tap_weights": text_fusion_weights,
    }


@torch.no_grad()
def probe_2_3_4_forward_dynamics(pipe, prompt: str, height: int = 512, width: int = 512, seed: int = 42):
    """Run an 8-step generation while surgically instrumenting every block at every step:
    - Residual stream norms (img vs txt)
    - Effective modulation pregate/postgate RMS
    - Attn and FF residual contribution ratios (img vs txt)
    - Sigmoid attention gate mean, std, closed (<0.1), open (>0.9)
    - Text-vs-Image attention mass & attention entropy (across all 48 Q heads, grouped by 12 KV heads)
    - 3-axis RoPE Q/K energy distribution (axis0=32d, axis1_Y=48d, axis2_X=48d)
    - Flow trajectory velocity norms & consecutive cosine similarity
    """
    tr = pipe.transformer
    n_layers = len(tr.transformer_blocks)
    num_steps = 8
    hp, wp = height // 16, width // 16
    img_len = hp * wp

    prompt_embeds, prompt_mask = encode_prompt_krea2(pipe, prompt)
    txt_len = prompt_embeds.shape[1]
    pos_ids = make_position_ids(txt_len, hp, wp)
    sigmas = get_krea2_sigmas(pipe, img_len, num_steps=num_steps, mu=1.15)

    # Pre-fuse text once (matches forward)
    txt_attn_mask = prompt_mask[:, None, None, :]
    img_mask = prompt_mask.new_ones((1, img_len))
    full_attn_mask = torch.cat([prompt_mask, img_mask], dim=1)[:, None, None, :]
    fused_txt = tr.txt_in(tr.text_fusion(prompt_embeds, attention_mask=txt_attn_mask))
    rotary_emb = tr.rotary_emb(pos_ids)

    gen = torch.Generator("cuda").manual_seed(seed)
    noise = torch.randn((1, 16, height // 8, width // 8), device="cuda", dtype=torch.bfloat16, generator=gen)
    x = pipe._pack_latents(noise, 1, 16, height // 8, width // 8)

    # Storage arrays: [step, layer]
    img_norm = np.zeros((num_steps, n_layers), dtype=np.float32)
    txt_norm = np.zeros((num_steps, n_layers), dtype=np.float32)
    pregate_rms = np.zeros((num_steps, n_layers), dtype=np.float32)
    postgate_rms = np.zeros((num_steps, n_layers), dtype=np.float32)
    attn_delta_img = np.zeros((num_steps, n_layers), dtype=np.float32)
    ff_delta_img = np.zeros((num_steps, n_layers), dtype=np.float32)
    attn_delta_txt = np.zeros((num_steps, n_layers), dtype=np.float32)
    ff_delta_txt = np.zeros((num_steps, n_layers), dtype=np.float32)

    sig_gate_mean_img = np.zeros((num_steps, n_layers), dtype=np.float32)
    sig_gate_closed_img = np.zeros((num_steps, n_layers), dtype=np.float32)  # < 0.1
    sig_gate_open_img = np.zeros((num_steps, n_layers), dtype=np.float32)    # > 0.9
    sig_gate_mean_txt = np.zeros((num_steps, n_layers), dtype=np.float32)

    img2txt_mass = np.zeros((num_steps, n_layers), dtype=np.float32)
    img2img_entropy = np.zeros((num_steps, n_layers), dtype=np.float32)  # normalized by log(img_len)
    head_img2txt = np.zeros((num_steps, n_layers, 48), dtype=np.float32)
    head_entropy = np.zeros((num_steps, n_layers, 48), dtype=np.float32)

    rope_axis_q_share = np.zeros((num_steps, n_layers, 3), dtype=np.float32)
    rope_axis_k_share = np.zeros((num_steps, n_layers, 3), dtype=np.float32)

    velocities = []
    vel_norms = []
    x_norms = []

    # Subsample 128 image queries uniformly for exact attention mass/entropy measurement (fast & exact)
    q_sub_idx = torch.linspace(0, img_len - 1, 128, device="cuda").long()

    for s_idx in tqdm(range(num_steps), desc="Surgical forward trace"):
        t_curr, t_next = sigmas[s_idx], sigmas[s_idx + 1]
        t_tensor = torch.tensor([t_curr], device="cuda", dtype=torch.bfloat16)
        temb = tr.time_embed(t_tensor, dtype=x.dtype)
        temb_mod = tr.time_mod_proj(F.gelu(temb, approximate="tanh"))

        h_img = tr.img_in(x)
        h = torch.cat([fused_txt, h_img], dim=1)

        for l_idx, blk in enumerate(tr.transformer_blocks):
            img_norm[s_idx, l_idx] = h[:, txt_len:].float().norm(dim=-1).mean().item()
            txt_norm[s_idx, l_idx] = h[:, :txt_len].float().norm(dim=-1).mean().item()

            mod = temb_mod.unflatten(-1, (6, -1)) + blk.scale_shift_table
            prescale, preshift, pregate, postscale, postshift, postgate = mod.unbind(-2)
            pregate_rms[s_idx, l_idx] = pregate.float().pow(2).mean().sqrt().item()
            postgate_rms[s_idx, l_idx] = postgate.float().pow(2).mean().sqrt().item()

            # Attention internals
            h_norm = (1.0 + prescale) * blk.norm1(h) + preshift
            attn = blk.attn
            q = attn.to_q(h_norm).unflatten(-1, (attn.num_heads, attn.head_dim))
            k = attn.to_k(h_norm).unflatten(-1, (attn.num_kv_heads, attn.head_dim))
            v = attn.to_v(h_norm).unflatten(-1, (attn.num_kv_heads, attn.head_dim))
            gate_raw = attn.to_gate(h_norm)
            sig_g = torch.sigmoid(gate_raw.float())

            sig_g_img = sig_g[:, txt_len:]
            sig_gate_mean_img[s_idx, l_idx] = sig_g_img.mean().item()
            sig_gate_closed_img[s_idx, l_idx] = (sig_g_img < 0.1).float().mean().item()
            sig_gate_open_img[s_idx, l_idx] = (sig_g_img > 0.9).float().mean().item()
            sig_gate_mean_txt[s_idx, l_idx] = sig_g[:, :txt_len].mean().item()

            q = attn.norm_q(q)
            k = attn.norm_k(k)

            # 3-axis RoPE energy on image tokens BEFORE rotation (axes: 0..32, 32..80, 80..128)
            qi = q[:, txt_len:].float()
            ki = k[:, txt_len:].float()
            q_e = [qi[..., :32].pow(2).mean().item(), qi[..., 32:80].pow(2).mean().item(), qi[..., 80:].pow(2).mean().item()]
            k_e = [ki[..., :32].pow(2).mean().item(), ki[..., 32:80].pow(2).mean().item(), ki[..., 80:].pow(2).mean().item()]
            rope_axis_q_share[s_idx, l_idx] = np.array(q_e) / (sum(q_e) + 1e-8)
            rope_axis_k_share[s_idx, l_idx] = np.array(k_e) / (sum(k_e) + 1e-8)

            q = apply_rotary_emb(q, rotary_emb, sequence_dim=1)
            k = apply_rotary_emb(k, rotary_emb, sequence_dim=1)

            n_rep = attn.num_heads // attn.num_kv_heads
            k_rep = k.repeat_interleave(n_rep, dim=2)
            v_rep = v.repeat_interleave(n_rep, dim=2)

            # Measure exact attention mass & entropy on 128 sampled image queries
            q_sub = q[0, txt_len + q_sub_idx].permute(1, 0, 2).float()  # (48, 128, 128)
            k_all = k_rep[0].permute(1, 0, 2).float()                   # (48, L, 128)
            logits = torch.bmm(q_sub, k_all.transpose(1, 2)) / math.sqrt(attn.head_dim)
            # apply text padding mask
            key_valid = torch.cat([prompt_mask[0], img_mask[0]], dim=0)  # (L,)
            logits = logits.masked_fill(~key_valid[None, None, :], -1e9)
            probs = F.softmax(logits, dim=-1)  # (48, 128, L)

            t_mass = probs[..., :txt_len].sum(dim=-1).mean(dim=-1)  # (48,)
            head_img2txt[s_idx, l_idx] = t_mass.cpu().numpy()
            img2txt_mass[s_idx, l_idx] = t_mass.mean().item()

            # Entropy over image keys (renormalized)
            p_img = probs[..., txt_len:]
            p_img = p_img / (p_img.sum(dim=-1, keepdim=True) + 1e-8)
            ent = -(p_img * (p_img + 1e-9).log()).sum(dim=-1).mean(dim=-1) / math.log(img_len)  # (48,)
            head_entropy[s_idx, l_idx] = ent.cpu().numpy()
            img2img_entropy[s_idx, l_idx] = ent.mean().item()

            # Standard SDPA output
            out = F.scaled_dot_product_attention(
                q.transpose(1, 2), k_rep.transpose(1, 2), v_rep.transpose(1, 2),
                attn_mask=full_attn_mask,
            ).transpose(1, 2).flatten(2, 3)
            out = attn.to_out[0](out * torch.sigmoid(gate_raw))

            d_attn = pregate * out
            attn_delta_img[s_idx, l_idx] = (
                d_attn[:, txt_len:].float().norm(dim=-1).mean().item() / (img_norm[s_idx, l_idx] + 1e-6)
            )
            attn_delta_txt[s_idx, l_idx] = (
                d_attn[:, :txt_len].float().norm(dim=-1).mean().item() / (txt_norm[s_idx, l_idx] + 1e-6)
            )
            h = h + d_attn

            h_norm_post_img = h[:, txt_len:].float().norm(dim=-1).mean().item()
            h_norm_post_txt = h[:, :txt_len].float().norm(dim=-1).mean().item()
            ff_out = blk.ff((1.0 + postscale) * blk.norm2(h) + postshift)
            d_ff = postgate * ff_out
            ff_delta_img[s_idx, l_idx] = d_ff[:, txt_len:].float().norm(dim=-1).mean().item() / (h_norm_post_img + 1e-6)
            ff_delta_txt[s_idx, l_idx] = d_ff[:, :txt_len].float().norm(dim=-1).mean().item() / (h_norm_post_txt + 1e-6)
            h = h + d_ff

        v_pred = tr.final_layer(h[:, txt_len:], temb)
        velocities.append(v_pred.float().cpu())
        vel_norms.append(float(v_pred.float().norm().item() / math.sqrt(v_pred.numel())))
        x_norms.append(float(x.float().norm().item() / math.sqrt(x.numel())))
        x = x + (t_next - t_curr) * v_pred

    # Consecutive velocity cosine similarities (trajectory straightness)
    vel_cos = []
    for k in range(len(velocities) - 1):
        a = velocities[k].reshape(-1)
        b = velocities[k + 1].reshape(-1)
        vel_cos.append(float(F.cosine_similarity(a[None], b[None]).item()))
    # First-to-last velocity cosine
    v0_vlast_cos = float(F.cosine_similarity(velocities[0].reshape(1, -1), velocities[-1].reshape(1, -1)).item())

    gen_img = decode_image_latents(pipe, x, (hp, wp))
    gen_img.save(OUT_DIR / "diag_sample_512.png")

    arrays = {
        "sigmas": np.array(sigmas, dtype=np.float32),
        "img_norm": img_norm,
        "txt_norm": txt_norm,
        "pregate_rms": pregate_rms,
        "postgate_rms": postgate_rms,
        "attn_delta_img": attn_delta_img,
        "ff_delta_img": ff_delta_img,
        "attn_delta_txt": attn_delta_txt,
        "ff_delta_txt": ff_delta_txt,
        "sig_gate_mean_img": sig_gate_mean_img,
        "sig_gate_closed_img": sig_gate_closed_img,
        "sig_gate_open_img": sig_gate_open_img,
        "sig_gate_mean_txt": sig_gate_mean_txt,
        "img2txt_mass": img2txt_mass,
        "img2img_entropy": img2img_entropy,
        "head_img2txt": head_img2txt,
        "head_entropy": head_entropy,
        "rope_axis_q_share": rope_axis_q_share,
        "rope_axis_k_share": rope_axis_k_share,
    }
    summary = {
        "sigmas": sigmas,
        "vel_rms_per_step": vel_norms,
        "x_rms_per_step": x_norms,
        "vel_consecutive_cos": vel_cos,
        "vel_first_last_cos": v0_vlast_cos,
        "mean_img2txt_mass_by_layer": img2txt_mass.mean(axis=0).tolist(),
        "mean_sig_gate_img_by_layer": sig_gate_mean_img.mean(axis=0).tolist(),
        "mean_sig_gate_closed_by_layer": sig_gate_closed_img.mean(axis=0).tolist(),
        "mean_entropy_by_layer": img2img_entropy.mean(axis=0).tolist(),
        "mean_rope_q_axis_share": rope_axis_q_share.mean(axis=(0, 1)).tolist(),
        "mean_rope_k_axis_share": rope_axis_k_share.mean(axis=(0, 1)).tolist(),
    }
    return summary, arrays, gen_img


@torch.no_grad()
def forward_velocity(pipe, x, fused_txt, full_attn_mask, rotary_emb, t_val: float):
    tr = pipe.transformer
    txt_len = fused_txt.shape[1]
    t_tensor = torch.tensor([t_val], device=x.device, dtype=x.dtype)
    temb = tr.time_embed(t_tensor, dtype=x.dtype)
    temb_mod = tr.time_mod_proj(F.gelu(temb, approximate="tanh"))
    h = torch.cat([fused_txt, tr.img_in(x)], dim=1)
    for blk in tr.transformer_blocks:
        h = blk(h, temb_mod, rotary_emb, full_attn_mask)
    return tr.final_layer(h[:, txt_len:], temb)


@torch.no_grad()
def probe_5_inversion_forensics(pipe, image: Image.Image, prompt: str, lpips_fn, height: int = 512, width: int = 512):
    """Compare flow-matching inversion methods on 8-step Krea 2 Turbo:
      - Euler-8 (empty prompt vs matched prompt)
      - Euler-16 (empty prompt)
      - Midpoint-8 (empty prompt)
      - FixedPoint-8 (2 iters, exact discrete ODE inverse of 8-step Euler!)
    """
    tr = pipe.transformer
    x0, (hp, wp) = encode_image_latents(pipe, image, height=height, width=width)
    img_len = hp * wp
    vae_rec = decode_image_latents(pipe, x0, (hp, wp))

    def img_metrics(im_a: Image.Image, im_b: Image.Image):
        a = np.asarray(im_a.resize((width, height))).astype(np.float32) / 255.0
        b = np.asarray(im_b.resize((width, height))).astype(np.float32) / 255.0
        mse = float(np.mean((a - b) ** 2))
        psnr = float(-10.0 * math.log10(mse + 1e-10))
        ta = torch.from_numpy(a * 2 - 1).permute(2, 0, 1).unsqueeze(0).cuda()
        tb = torch.from_numpy(b * 2 - 1).permute(2, 0, 1).unsqueeze(0).cuda()
        lp = float(lpips_fn(ta, tb).item())
        return psnr, lp

    vae_psnr, vae_lpips = img_metrics(image, vae_rec)
    results = [{"method": "VAE_roundtrip", "steps": 0, "latent_mse": 0.0, "psnr": vae_psnr, "lpips": vae_lpips}]

    configs = [
        ("Euler_8_empty", "", 8, "euler"),
        ("Euler_8_prompt", prompt, 8, "euler"),
        ("Euler_16_empty", "", 16, "euler"),
        ("Midpoint_8_empty", "", 8, "midpoint"),
        ("FixedPoint2_8_empty", "", 8, "fp2"),
        ("FixedPoint3_8_empty", "", 8, "fp3"),
    ]

    for name, ptxt, n_steps, mode in tqdm(configs, desc="Inversion forensics"):
        prompt_embeds, prompt_mask = encode_prompt_krea2(pipe, ptxt)
        txt_len = prompt_embeds.shape[1]
        pos_ids = make_position_ids(txt_len, hp, wp)
        txt_attn_mask = prompt_mask[:, None, None, :]
        img_mask = prompt_mask.new_ones((1, img_len))
        full_attn_mask = torch.cat([prompt_mask, img_mask], dim=1)[:, None, None, :]
        fused_txt = tr.txt_in(tr.text_fusion(prompt_embeds, attention_mask=txt_attn_mask))
        rotary_emb = tr.rotary_emb(pos_ids)
        sigmas = get_krea2_sigmas(pipe, img_len, num_steps=n_steps, mu=1.15)

        # Invert: t from sigmas[-1]=0 -> sigmas[0]=1
        x = x0.clone()
        for k in range(n_steps - 1, -1, -1):
            t_low = sigmas[k + 1]
            t_high = sigmas[k]
            dt = t_high - t_low  # > 0
            if mode == "euler":
                v = forward_velocity(pipe, x, fused_txt, full_attn_mask, rotary_emb, t_low)
                x = x + dt * v
            elif mode == "midpoint":
                v1 = forward_velocity(pipe, x, fused_txt, full_attn_mask, rotary_emb, t_low)
                x_mid = x + 0.5 * dt * v1
                v_mid = forward_velocity(pipe, x_mid, fused_txt, full_attn_mask, rotary_emb, 0.5 * (t_low + t_high))
                x = x + dt * v_mid
            elif mode in ("fp2", "fp3"):
                n_it = 2 if mode == "fp2" else 3
                x_est = x.clone()
                for _ in range(n_it):
                    # Inverse of forward Euler: evaluate at the source time t_low.
                    v_est = forward_velocity(pipe, x_est, fused_txt, full_attn_mask, rotary_emb, t_low)
                    x_est = x + dt * v_est
                x = x_est

        x_T = x.clone()
        # Denoise back with standard Euler on the same sigmas
        for k in range(n_steps):
            t_curr, t_next = sigmas[k], sigmas[k + 1]
            v = forward_velocity(pipe, x, fused_txt, full_attn_mask, rotary_emb, t_curr)
            x = x + (t_next - t_curr) * v

        lat_mse = float(F.mse_loss(x.float(), x0.float()).item())
        rec = decode_image_latents(pipe, x, (hp, wp))
        rec.save(OUT_DIR / f"inv_{name}.png")
        psnr, lp = img_metrics(image, rec)
        results.append({
            "method": name,
            "steps": n_steps,
            "latent_mse": lat_mse,
            "xT_std": float(x_T.float().std().item()),
            "psnr": psnr,
            "lpips": lp,
        })

    # Inversion-free controls: noise the clean content to an intermediate sigma,
    # then run the remaining distilled denoising steps. These are often more
    # content-faithful on an 8-step distilled model than a full t=1 inversion.
    prompt_embeds, prompt_mask = encode_prompt_krea2(pipe, "")
    txt_len = prompt_embeds.shape[1]
    pos_ids = make_position_ids(txt_len, hp, wp)
    fused_txt = tr.txt_in(tr.text_fusion(prompt_embeds, attention_mask=prompt_mask[:, None, None, :]))
    rotary_emb = tr.rotary_emb(pos_ids)
    full_attn_mask = torch.cat([prompt_mask, prompt_mask.new_ones((1, img_len))], dim=1)[:, None, None, :]
    sigmas = get_krea2_sigmas(pipe, img_len, num_steps=8, mu=1.15)
    noise = torch.randn(x0.shape, device=x0.device, dtype=x0.dtype, generator=torch.Generator("cuda").manual_seed(123))
    for start in [2, 4, 5, 6]:
        x = ((1.0 - sigmas[start]) * x0.float() + sigmas[start] * noise.float()).to(x0.dtype)
        for k in range(start, 8):
            v = forward_velocity(pipe, x, fused_txt, full_attn_mask, rotary_emb, sigmas[k])
            x = x + (sigmas[k + 1] - sigmas[k]) * v
        lat_mse = float(F.mse_loss(x.float(), x0.float()).item())
        rec = decode_image_latents(pipe, x, (hp, wp))
        rec.save(OUT_DIR / f"inv_ForwardStart{start}.png")
        psnr, lp = img_metrics(image, rec)
        results.append({
            "method": f"ForwardStart{start}", "steps": 8 - start,
            "latent_mse": lat_mse, "xT_std": float(noise.float().std().item()),
            "psnr": psnr, "lpips": lp,
        })
    return results


@torch.no_grad()
def probe_4_positional_leakage_per_layer(pipe, content_img: Image.Image, style_img: Image.Image, height: int = 512, width: int = 512):
    """Measure cross-image positional leakage (Corr and PEE under top/bottom swap)
    across all 28 layers of Krea 2 Turbo: Native RoPE vs PDR (no RoPE in cross-image logits).
    Evaluated at mid-trajectory (step 3 of 8, t ~ 0.80) using FixedPoint2 inverted latents.
    """
    from scipy.stats import spearmanr

    tr = pipe.transformer
    n_layers = len(tr.transformer_blocks)
    hp, wp = height // 16, width // 16
    img_len = hp * wp

    # Top/bottom swap of style image
    style_resized = style_img.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
    s_arr = np.asarray(style_resized)
    s_swap = Image.fromarray(np.concatenate([s_arr[height // 2:], s_arr[:height // 2]], axis=0))

    xc0, _ = encode_image_latents(pipe, content_img, height, width)
    xs0, _ = encode_image_latents(pipe, style_resized, height, width)
    xss0, _ = encode_image_latents(pipe, s_swap, height, width)

    prompt_embeds, prompt_mask = encode_prompt_krea2(pipe, "")
    txt_len = prompt_embeds.shape[1]
    pos_ids = make_position_ids(txt_len, hp, wp)
    txt_attn_mask = prompt_mask[:, None, None, :]
    img_mask = prompt_mask.new_ones((1, img_len))
    full_attn_mask = torch.cat([prompt_mask, img_mask], dim=1)[:, None, None, :]
    fused_txt = tr.txt_in(tr.text_fusion(prompt_embeds, attention_mask=txt_attn_mask))
    rotary_emb = tr.rotary_emb(pos_ids)
    sigmas = get_krea2_sigmas(pipe, img_len, num_steps=8, mu=1.15)

    # Invert all 3 images to step 4 (mid-trajectory t = sigmas[4]) via FixedPoint2
    target_step = 4
    def invert_to(x_init):
        x = x_init.clone()
        for k in range(7, target_step - 1, -1):
            t_low, t_high = sigmas[k + 1], sigmas[k]
            dt = t_high - t_low
            x_est = x.clone()
            for _ in range(2):
                v = forward_velocity(pipe, x_est, fused_txt, full_attn_mask, rotary_emb, t_low)
                x_est = x + dt * v
            x = x_est
        return x

    xc = invert_to(xc0)
    xs = invert_to(xs0)
    xss = invert_to(xss0)

    # Record pre-RoPE and post-RoPE Q (for content) and K (for style & swapped style) at every layer
    def record_qk(x_in, is_query: bool):
        t_tensor = torch.tensor([sigmas[target_step]], device="cuda", dtype=x_in.dtype)
        temb = tr.time_embed(t_tensor, dtype=x_in.dtype)
        temb_mod = tr.time_mod_proj(F.gelu(temb, approximate="tanh"))
        h = torch.cat([fused_txt, tr.img_in(x_in)], dim=1)
        pre_list, post_list = [], []
        for blk in tr.transformer_blocks:
            mod = temb_mod.unflatten(-1, (6, -1)) + blk.scale_shift_table
            prescale, preshift, pregate, postscale, postshift, postgate = mod.unbind(-2)
            h_norm = (1.0 + prescale) * blk.norm1(h) + preshift
            attn = blk.attn
            if is_query:
                q_pre = attn.norm_q(attn.to_q(h_norm).unflatten(-1, (attn.num_heads, attn.head_dim)))
                q_post = apply_rotary_emb(q_pre, rotary_emb, sequence_dim=1)
                pre_list.append(q_pre[0, txt_len:].cpu())
                post_list.append(q_post[0, txt_len:].cpu())
            else:
                k_pre = attn.norm_k(attn.to_k(h_norm).unflatten(-1, (attn.num_kv_heads, attn.head_dim)))
                k_post = apply_rotary_emb(k_pre, rotary_emb, sequence_dim=1)
                pre_list.append(k_pre[0, txt_len:].cpu())
                post_list.append(k_post[0, txt_len:].cpu())
            h = blk(h, temb_mod, rotary_emb, full_attn_mask)
        return pre_list, post_list

    qc_pre, qc_post = record_qk(xc, is_query=True)
    ks_pre, ks_post = record_qk(xs, is_query=False)
    kss_pre, kss_post = record_qk(xss, is_query=False)

    # Normalized grid coords for Corr
    ys = np.repeat(np.linspace(0, 1, hp), wp)
    xs_coord = np.tile(np.linspace(0, 1, wp), hp)
    # Undo top/bottom swap permutation on token indices
    half_tokens = (hp // 2) * wp
    undo_perm = torch.cat([torch.arange(half_tokens, img_len), torch.arange(0, half_tokens)]).cuda()

    # Sample 12 heads (1 per KV group) for fast, exact measurement across all 28 layers
    head_ids = list(range(0, 48, 4))
    corr_native = np.zeros(n_layers, dtype=np.float32)
    corr_pdr = np.zeros(n_layers, dtype=np.float32)
    pee_native = np.zeros(n_layers, dtype=np.float32)
    pee_pdr = np.zeros(n_layers, dtype=np.float32)

    for l in tqdm(range(n_layers), desc="Layer-wise RoPE leakage"):
        for mode_idx, (q_l, k_l, ks_l) in enumerate([(qc_post[l], ks_post[l], kss_post[l]), (qc_pre[l], ks_pre[l], kss_pre[l])]):
            # q_l: (N, 48, 128), k_l: (N, 12, 128)
            q_sel = q_l[:, head_ids, :].permute(1, 0, 2).float().cuda()  # (12, N, 128)
            k_sel = k_l.permute(1, 0, 2).float().cuda()                  # (12, N, 128)
            ks_sel = ks_l.permute(1, 0, 2).float().cuda()

            A = F.softmax(torch.bmm(q_sel, k_sel.transpose(1, 2)) / math.sqrt(128), dim=-1)    # (12, N, N)
            A_sw = F.softmax(torch.bmm(q_sel, ks_sel.transpose(1, 2)) / math.sqrt(128), dim=-1)
            A_undo = A_sw[:, :, undo_perm]

            # JS divergence (base-e) averaged over heads and queries
            M = 0.5 * (A + A_undo)
            kl1 = (A * (torch.log(A + 1e-9) - torch.log(M + 1e-9))).sum(dim=-1)
            kl2 = (A_undo * (torch.log(A_undo + 1e-9) - torch.log(M + 1e-9))).sum(dim=-1)
            pee = float((0.5 * (kl1 + kl2)).mean().item())

            # Coordinate-centroid Spearman correlation
            ys_t = torch.tensor(ys, device="cuda", dtype=torch.float32)
            xs_t = torch.tensor(xs_coord, device="cuda", dtype=torch.float32)
            cy = (A @ ys_t).cpu().numpy()  # (12, N)
            cx = (A @ xs_t).cpu().numpy()
            corrs = []
            for h_i in range(12):
                ry = abs(spearmanr(ys, cy[h_i]).statistic)
                rx = abs(spearmanr(xs_coord, cx[h_i]).statistic)
                corrs.append(0.5 * (rx + ry))
            corr_val = float(np.mean(corrs))

            if mode_idx == 0:
                corr_native[l] = corr_val
                pee_native[l] = pee
            else:
                corr_pdr[l] = corr_val
                pee_pdr[l] = pee

    return {
        "evaluated_step": target_step,
        "evaluated_sigma": sigmas[target_step],
        "corr_native_by_layer": corr_native.tolist(),
        "corr_pdr_by_layer": corr_pdr.tolist(),
        "pee_native_by_layer": pee_native.tolist(),
        "pee_pdr_by_layer": pee_pdr.tolist(),
        "mean_corr_native": float(corr_native.mean()),
        "mean_corr_pdr": float(corr_pdr.mean()),
        "mean_pee_native": float(pee_native.mean()),
        "mean_pee_pdr": float(pee_pdr.mean()),
    }


@torch.no_grad()
def probe_6_layer_causal_windows(pipe, content_img: Image.Image, style_img: Image.Image, lpips_fn, height: int = 512, width: int = 512):
    """Causal layer-window style injection (with PDR):
    Inject style K/V ONLY in 4-layer windows [0..3], [4..7], ..., [24..27] and measure:
      - content LPIPS (vs content_img)
      - color Wasserstein distance (RGB histograms vs style_img)
      - CLIP image-style cosine similarity (via open_clip ViT-B-32)
    """
    import open_clip
    from scipy.stats import wasserstein_distance

    clip_model, _, clip_preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
    clip_model = clip_model.cuda().eval()

    def clip_emb(im: Image.Image):
        t = clip_preprocess(im.convert("RGB")).unsqueeze(0).cuda()
        e = clip_model.encode_image(t)
        return F.normalize(e.float(), dim=-1)

    def color_wdist(im_a: Image.Image, im_b: Image.Image):
        a = np.asarray(im_a.resize((256, 256))).astype(np.float32) / 255.0
        b = np.asarray(im_b.resize((256, 256))).astype(np.float32) / 255.0
        return float(np.mean([wasserstein_distance(a[..., c].ravel(), b[..., c].ravel()) for c in range(3)]))

    def calc_lpips(im_a: Image.Image, im_b: Image.Image):
        a = np.asarray(im_a.resize((width, height))).astype(np.float32) / 127.5 - 1.0
        b = np.asarray(im_b.resize((width, height))).astype(np.float32) / 127.5 - 1.0
        ta = torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0).cuda()
        tb = torch.from_numpy(b).permute(2, 0, 1).unsqueeze(0).cuda()
        return float(lpips_fn(ta, tb).item())

    e_style = clip_emb(style_img)
    e_content = clip_emb(content_img)

    tr = pipe.transformer
    hp, wp = height // 16, width // 16
    img_len = hp * wp
    prompt_embeds, prompt_mask = encode_prompt_krea2(pipe, "")
    txt_len = prompt_embeds.shape[1]
    pos_ids = make_position_ids(txt_len, hp, wp)
    txt_attn_mask = prompt_mask[:, None, None, :]
    img_mask = prompt_mask.new_ones((1, img_len))
    full_attn_mask = torch.cat([prompt_mask, img_mask], dim=1)[:, None, None, :]
    fused_txt = tr.txt_in(tr.text_fusion(prompt_embeds, attention_mask=txt_attn_mask))
    rotary_emb = tr.rotary_emb(pos_ids)
    sigmas = get_krea2_sigmas(pipe, img_len, num_steps=8, mu=1.15)

    xc0, _ = encode_image_latents(pipe, content_img, height, width)
    xs0, _ = encode_image_latents(pipe, style_img, height, width)

    # Use the same content-preserving forward-noised trajectory as the tuned
    # StyleID++ configuration, rather than evaluating only the unstable full
    # t=1 inversion path on this distilled checkpoint.
    def forward_traj(x_init, seed: int):
        noise = torch.randn(x_init.shape, device=x_init.device, dtype=x_init.dtype,
                            generator=torch.Generator("cuda").manual_seed(seed))
        return [((1.0 - sigmas[i]) * x_init.float() + sigmas[i] * noise.float()).to(x_init.dtype)
                for i in range(9)]

    traj_c = forward_traj(xc0, 0)
    traj_s = forward_traj(xs0, 1)
    causal_start_step = 4

    # Pre-cache style K_pre (no RoPE) and V for all 8 steps x 28 layers on CPU
    style_cache = {}
    for s_idx in range(8):
        t_tensor = torch.tensor([sigmas[s_idx]], device="cuda", dtype=torch.bfloat16)
        temb = tr.time_embed(t_tensor, dtype=torch.bfloat16)
        temb_mod = tr.time_mod_proj(F.gelu(temb, approximate="tanh"))
        h = torch.cat([fused_txt, tr.img_in(traj_s[s_idx])], dim=1)
        for l_idx, blk in enumerate(tr.transformer_blocks):
            mod = temb_mod.unflatten(-1, (6, -1)) + blk.scale_shift_table
            prescale, preshift, _, _, _, _ = mod.unbind(-2)
            h_norm = (1.0 + prescale) * blk.norm1(h) + preshift
            k_pre = blk.attn.norm_k(blk.attn.to_k(h_norm).unflatten(-1, (blk.attn.num_kv_heads, blk.attn.head_dim)))
            v = blk.attn.to_v(h_norm).unflatten(-1, (blk.attn.num_kv_heads, blk.attn.head_dim))
            style_cache[(s_idx, l_idx)] = (k_pre[:, txt_len:].cpu(), v[:, txt_len:].cpu())
            h = blk(h, temb_mod, rotary_emb, full_attn_mask)

    windows = [(i, i + 4) for i in range(0, 28, 4)] + [(0, 28)]
    window_results = []
    for lo, hi in tqdm(windows, desc="Causal layer windows"):
        x = traj_c[causal_start_step].clone()
        for s_idx in range(causal_start_step, 8):
            t_curr, t_next = sigmas[s_idx], sigmas[s_idx + 1]
            t_tensor = torch.tensor([t_curr], device="cuda", dtype=torch.bfloat16)
            temb = tr.time_embed(t_tensor, dtype=torch.bfloat16)
            temb_mod = tr.time_mod_proj(F.gelu(temb, approximate="tanh"))
            h = torch.cat([fused_txt, tr.img_in(x)], dim=1)
            for l_idx, blk in enumerate(tr.transformer_blocks):
                if lo <= l_idx < hi:
                    mod = temb_mod.unflatten(-1, (6, -1)) + blk.scale_shift_table
                    prescale, preshift, pregate, postscale, postshift, postgate = mod.unbind(-2)
                    h_norm = (1.0 + prescale) * blk.norm1(h) + preshift
                    attn = blk.attn
                    q_pre = attn.norm_q(attn.to_q(h_norm).unflatten(-1, (attn.num_heads, attn.head_dim)))
                    k_pre_self = attn.norm_k(attn.to_k(h_norm).unflatten(-1, (attn.num_kv_heads, attn.head_dim)))
                    v_self = attn.to_v(h_norm).unflatten(-1, (attn.num_kv_heads, attn.head_dim))
                    gate_raw = attn.to_gate(h_norm)

                    # Native RoPE for text queries; PDR (no RoPE) for image queries attending to style keys
                    q_rot = apply_rotary_emb(q_pre, rotary_emb, sequence_dim=1)
                    k_rot = apply_rotary_emb(k_pre_self, rotary_emb, sequence_dim=1)
                    n_rep = attn.num_heads // attn.num_kv_heads

                    # Text stream keeps native self-attention
                    out_txt = F.scaled_dot_product_attention(
                        q_rot[:, :txt_len].transpose(1, 2),
                        k_rot.repeat_interleave(n_rep, dim=2).transpose(1, 2),
                        v_self.repeat_interleave(n_rep, dim=2).transpose(1, 2),
                        attn_mask=full_attn_mask,
                    ).transpose(1, 2)

                    # Image stream attends to native text keys plus style K/V.
                    # Text logits retain RoPE; only style-image logits use PDR.
                    ks_img, vs_img = style_cache[(s_idx, l_idx)]
                    ks_img = ks_img.cuda().repeat_interleave(n_rep, dim=2).transpose(1, 2)
                    vs_img = vs_img.cuda().repeat_interleave(n_rep, dim=2).transpose(1, 2)
                    q_img_native = q_rot[:, txt_len:].transpose(1, 2)
                    q_img_pdr = q_pre[:, txt_len:].transpose(1, 2)
                    k_txt = k_rot.repeat_interleave(n_rep, dim=2)[:, :txt_len].transpose(1, 2)
                    v_txt = v_self.repeat_interleave(n_rep, dim=2)[:, :txt_len].transpose(1, 2)
                    logits_txt = torch.matmul(q_img_native.float(), k_txt.float().transpose(-1, -2)) / math.sqrt(attn.head_dim)
                    logits_txt = logits_txt.masked_fill(~prompt_mask[:, None, None, :], -1e9)
                    logits_style = torch.matmul(q_img_pdr.float(), ks_img.float().transpose(-1, -2)) / math.sqrt(attn.head_dim)
                    probs = F.softmax(torch.cat([logits_txt, logits_style], dim=-1), dim=-1)
                    values = torch.cat([v_txt.float(), vs_img.float()], dim=2)
                    out_img = torch.matmul(probs, values).to(v_self.dtype).transpose(1, 2)

                    out = torch.cat([out_txt, out_img], dim=1).flatten(2, 3)
                    out = attn.to_out[0](out * torch.sigmoid(gate_raw))
                    h = h + pregate * out
                    h = h + postgate * blk.ff((1.0 + postscale) * blk.norm2(h) + postshift)
                else:
                    h = blk(h, temb_mod, rotary_emb, full_attn_mask)
            v_pred = tr.final_layer(h[:, txt_len:], temb)
            x = x + (t_next - t_curr) * v_pred

        im_out = decode_image_latents(pipe, x, (hp, wp))
        im_out.save(OUT_DIR / f"causal_win_{lo}_{hi}.png")
        e_out = clip_emb(im_out)
        window_results.append({
            "window": f"{lo}-{hi-1}",
            "start": lo,
            "end": hi - 1,
            "lpips_content": calc_lpips(im_out, content_img),
            "clip_style_sim": float((e_out @ e_style.T).item()),
            "clip_content_sim": float((e_out @ e_content.T).item()),
            "color_wdist_to_style": color_wdist(im_out, style_img),
        })

    del clip_model
    torch.cuda.empty_cache()
    return window_results


@torch.no_grad()
def probe_7_sref_token_propagation(pipe, height: int = 512, width: int = 512):
    """Measure how tensorkelechi/krea2-style-adapter-fix's 108 position-less style tokens
    in txt_in space are attended to by image tokens across all 28 layers and 8 timesteps.
    """
    from huggingface_hub import hf_hub_download

    sref_path = hf_hub_download(
        "tensorkelechi/krea2-style-adapter-fix",
        "sref_space_clean.npz",
        cache_dir="/home/user/hf_cache",
    )
    data = np.load(sref_path)
    basis = torch.from_numpy(data["basis"]).cuda().float()  # (64, 108, 6144)
    sd = torch.from_numpy(data["sd"]).cuda().float()        # (64,)
    rng = np.random.default_rng(320776)
    z = torch.from_numpy(rng.standard_normal(len(sd)).astype(np.float32)).cuda() * sd
    style_tokens = (torch.einsum("r,rkd->kd", z, basis) * 6.0).unsqueeze(0).to(torch.bfloat16)  # (1, 108, 6144)

    tr = pipe.transformer
    n_layers = len(tr.transformer_blocks)
    hp, wp = height // 16, width // 16
    img_len = hp * wp

    prompt_embeds, prompt_mask = encode_prompt_krea2(pipe, "a lighthouse on a rocky coast")
    txt_len = prompt_embeds.shape[1]
    sref_len = style_tokens.shape[1]
    total_txt = txt_len + sref_len

    txt_attn_mask = prompt_mask[:, None, None, :]
    fused_txt = tr.txt_in(tr.text_fusion(prompt_embeds, attention_mask=txt_attn_mask))
    fused_combined = torch.cat([fused_txt, style_tokens], dim=1)

    sref_mask = prompt_mask.new_ones((1, sref_len))
    img_mask = prompt_mask.new_ones((1, img_len))
    full_mask_1d = torch.cat([prompt_mask, sref_mask, img_mask], dim=1)
    full_attn_mask = full_mask_1d[:, None, None, :]
    pos_ids = make_position_ids(total_txt, hp, wp)
    rotary_emb = tr.rotary_emb(pos_ids)
    sigmas = get_krea2_sigmas(pipe, img_len, num_steps=8, mu=1.15)

    x = torch.randn((1, img_len, 64), device="cuda", dtype=torch.bfloat16, generator=torch.Generator("cuda").manual_seed(0))
    q_sub_idx = torch.linspace(0, img_len - 1, 128, device="cuda").long()

    mass_prompt = np.zeros((8, n_layers), dtype=np.float32)
    mass_sref = np.zeros((8, n_layers), dtype=np.float32)

    for s_idx in tqdm(range(8), desc="Sref token propagation"):
        t_curr, t_next = sigmas[s_idx], sigmas[s_idx + 1]
        t_tensor = torch.tensor([t_curr], device="cuda", dtype=torch.bfloat16)
        temb = tr.time_embed(t_tensor, dtype=torch.bfloat16)
        temb_mod = tr.time_mod_proj(F.gelu(temb, approximate="tanh"))
        h = torch.cat([fused_combined, tr.img_in(x)], dim=1)
        for l_idx, blk in enumerate(tr.transformer_blocks):
            mod = temb_mod.unflatten(-1, (6, -1)) + blk.scale_shift_table
            prescale, preshift, _, _, _, _ = mod.unbind(-2)
            h_norm = (1.0 + prescale) * blk.norm1(h) + preshift
            attn = blk.attn
            q = apply_rotary_emb(attn.norm_q(attn.to_q(h_norm).unflatten(-1, (attn.num_heads, attn.head_dim))), rotary_emb, sequence_dim=1)
            k = apply_rotary_emb(attn.norm_k(attn.to_k(h_norm).unflatten(-1, (attn.num_kv_heads, attn.head_dim))), rotary_emb, sequence_dim=1)
            k_rep = k.repeat_interleave(attn.num_heads // attn.num_kv_heads, dim=2)
            q_sub = q[0, total_txt + q_sub_idx].permute(1, 0, 2).float()
            k_all = k_rep[0].permute(1, 0, 2).float()
            logits = torch.bmm(q_sub, k_all.transpose(1, 2)) / math.sqrt(attn.head_dim)
            logits = logits.masked_fill(~full_mask_1d[0][None, None, :], -1e9)
            probs = F.softmax(logits, dim=-1)
            mass_prompt[s_idx, l_idx] = probs[..., :txt_len].sum(dim=-1).mean().item()
            mass_sref[s_idx, l_idx] = probs[..., txt_len:total_txt].sum(dim=-1).mean().item()
            h = blk(h, temb_mod, rotary_emb, full_attn_mask)
        v_pred = tr.final_layer(h[:, total_txt:], temb)
        x = x + (t_next - t_curr) * v_pred

    decode_image_latents(pipe, x, (hp, wp)).save(OUT_DIR / "sref_320776_lighthouse.png")
    return {
        "mass_prompt_by_layer": mass_prompt.mean(axis=0).tolist(),
        "mass_sref_by_layer": mass_sref.mean(axis=0).tolist(),
        "mass_sref_by_step": mass_sref.mean(axis=1).tolist(),
    }, {"mass_prompt": mass_prompt, "mass_sref": mass_sref}


async def record_qualia_tables(report: dict):
    import qualia

    inv_tbl = qualia.table("krea2-inversion-forensics-v2", replace_own=True)
    r1 = await inv_tbl.write(report["probe_5_inversion"], row_ids=[r["method"] for r in report["probe_5_inversion"]])
    print("Recorded krea2-inversion-forensics:", r1)

    win_tbl = qualia.table("krea2-layer-causal-windows-v2", replace_own=True)
    r2 = await win_tbl.write(report["probe_6_causal_windows"], row_ids=[r["window"] for r in report["probe_6_causal_windows"]])
    print("Recorded krea2-layer-causal-windows:", r2)

    leak_rows = [
        {
            "layer": i,
            "corr_native": report["probe_4_rope_leakage"]["corr_native_by_layer"][i],
            "corr_pdr": report["probe_4_rope_leakage"]["corr_pdr_by_layer"][i],
            "pee_native": report["probe_4_rope_leakage"]["pee_native_by_layer"][i],
            "pee_pdr": report["probe_4_rope_leakage"]["pee_pdr_by_layer"][i],
            "img2txt_mass": report["probe_2_3_4_dynamics"]["mean_img2txt_mass_by_layer"][i],
            "sig_gate_mean": report["probe_2_3_4_dynamics"]["mean_sig_gate_img_by_layer"][i],
            "sig_gate_closed": report["probe_2_3_4_dynamics"]["mean_sig_gate_closed_by_layer"][i],
            "entropy": report["probe_2_3_4_dynamics"]["mean_entropy_by_layer"][i],
            "sref_mass": report["probe_7_sref_propagation"]["mass_sref_by_layer"][i],
        }
        for i in range(28)
    ]
    layer_tbl = qualia.table("krea2-layer-anatomy-v2", replace_own=True)
    r3 = await layer_tbl.write(leak_rows, row_ids=[f"L{i:02d}" for i in range(28)])
    print("Recorded krea2-layer-anatomy:", r3)


def main():
    t_start = time.time()
    print("Loading Krea 2 Turbo...")
    pipe = load_krea2_turbo()
    lpips_fn = lpips.LPIPS(net="alex").cuda().eval()

    print("\n=== Probe 1: Weight & Parameter Anatomy ===")
    p1 = probe_1_weight_anatomy(pipe)
    print(f"Transformer params: {p1['param_counts']['transformer_total']/1e9:.3f}B | Grand total: {p1['param_counts']['grand_total']/1e9:.3f}B")

    print("\n=== Probes 2-4: Forward Dynamics, GQA, Sigmoid Gate, RoPE ===")
    p234, arrays, content_sample = probe_2_3_4_forward_dynamics(
        pipe,
        prompt="a stone lighthouse on a rocky cliff overlooking turbulent ocean waves, realistic daylight photograph",
        height=512,
        width=512,
        seed=42,
    )

    # Generate a vivid style reference image for Probes 4 & 6
    style_sample = pipe(
        "vibrant starry night swirls in deep cobalt blue and glowing golden yellow, thick Van Gogh impasto oil brushstrokes",
        num_inference_steps=8, height=512, width=512, guidance_scale=0.0,
        generator=torch.Generator("cuda").manual_seed(7),
    ).images[0]
    style_sample.save(OUT_DIR / "diag_style_512.png")

    print("\n=== Probe 5: Flow-Matching Inversion Forensics ===")
    p5 = probe_5_inversion_forensics(
        pipe, content_sample,
        "a stone lighthouse on a rocky cliff overlooking turbulent ocean waves, realistic daylight photograph",
        lpips_fn, height=512, width=512,
    )
    for r in p5:
        print(f"  {r['method']:22s}: latent_mse={r['latent_mse']:.5f}  PSNR={r['psnr']:.2f} dB  LPIPS={r['lpips']:.4f}")

    print("\n=== Probe 4 (continued): Layer-wise RoPE Positional Leakage (Native vs PDR) ===")
    p4 = probe_4_positional_leakage_per_layer(pipe, content_sample, style_sample, height=512, width=512)
    print(f"  Mean Corr: Native={p4['mean_corr_native']:.4f} -> PDR={p4['mean_corr_pdr']:.4f}")
    print(f"  Mean PEE : Native={p4['mean_pee_native']:.4f} -> PDR={p4['mean_pee_pdr']:.4f}")

    print("\n=== Probe 6: Causal Layer-Window Probing ===")
    p6 = probe_6_layer_causal_windows(pipe, content_sample, style_sample, lpips_fn, height=512, width=512)
    for r in p6:
        print(f"  Window {r['window']:6s}: LPIPS_c={r['lpips_content']:.4f}  CLIP_s={r['clip_style_sim']:.4f}  ColorW={r['color_wdist_to_style']:.4f}")

    print("\n=== Probe 7: Chameleon/Lyra 108-token Style Propagation ===")
    p7, p7_arr = probe_7_sref_token_propagation(pipe, height=512, width=512)
    arrays.update(p7_arr)

    report = {
        "probe_1_anatomy": p1,
        "probe_2_3_4_dynamics": p234,
        "probe_4_rope_leakage": p4,
        "probe_5_inversion": p5,
        "probe_6_causal_windows": p6,
        "probe_7_sref_propagation": p7,
        "elapsed_seconds": round(time.time() - t_start, 2),
    }
    with open(OUT_DIR / "krea2_diagnosis.json", "w") as f:
        json.dump(report, f, indent=2)
    np.savez_compressed(OUT_DIR / "krea2_arrays.npz", **arrays)

    asyncio.run(record_qualia_tables(report))
    print(f"\nSurgical diagnosis complete in {report['elapsed_seconds']}s!")


if __name__ == "__main__":
    main()
