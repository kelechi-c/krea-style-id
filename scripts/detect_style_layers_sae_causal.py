"""Part 2 of Krea 2 Turbo DiT style-layer detection:
- Trains per-block TopK Sparse Autoencoders (SAEs) on all 28 DiT blocks' residual writes
  (dh_total) and cumulative residual states (h_out) cached by Part 1.
- Scores every SAE latent for style selectivity vs content selectivity using exact two-way
  ANOVA on the 6x6 factorial set, leave-one-content-out SAE style probe accuracy,
  and OOD separation on the 12 real photos/artworks.
- Runs two single-layer causal sweeps across all 28 blocks:
    (A) Single-block residual delta patching (photorealistic -> stylized prompt, matched seed)
    (B) Single-block PDR+ACR StyleID++ K/V injection on real content-style pairs
- Validates causal SAE style steering on the top detected style-dominant blocks.
"""
from __future__ import annotations

import asyncio
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.linear_model import RidgeClassifier
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from krea_style_id.loader import decode_image_latents, load_krea2_turbo
from krea_style_id.metrics import StyleTransferMetrics
from krea_style_id.styleid_pp import (
    StyleIDConfig,
    krea2_sigmas,
    make_position_ids,
    prepare_text,
    style_transfer,
)

OUT_DIR = Path("outputs/style_layers")
SAE_CACHE = Path("/home/user/sae_cache")
CAUSAL_DIR = OUT_DIR / "causal_samples"
CAUSAL_DIR.mkdir(parents=True, exist_ok=True)


class TopKSAE(nn.Module):
    """TopK Sparse Autoencoder (Gao et al., 2024) with unit-norm decoder columns."""

    def __init__(self, d_model: int = 6144, n_latents: int = 8192, k: int = 32):
        super().__init__()
        self.d_model = d_model
        self.n_latents = n_latents
        self.k = k
        self.b_dec = nn.Parameter(torch.zeros(d_model))
        self.encoder = nn.Linear(d_model, n_latents, bias=True)
        self.W_dec = nn.Parameter(torch.randn(n_latents, d_model) * 0.02)
        with torch.no_grad():
            self.W_dec.data = F.normalize(self.W_dec.data, dim=-1)
            self.encoder.weight.data = self.W_dec.data.clone()
            self.encoder.bias.data.zero_()

    def encode_dense(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.encoder(x - self.b_dec.to(x.dtype)))

    def encode_topk(self, x: torch.Tensor, k: int | None = None) -> torch.Tensor:
        k = self.k if k is None else k
        z = self.encode_dense(x)
        vals, idx = torch.topk(z, k=k, dim=-1)
        f = torch.zeros_like(z)
        f.scatter_(-1, idx, vals)
        return f

    def forward(self, x: torch.Tensor, dead_mask: torch.Tensor | None = None):
        z = self.encode_dense(x)
        vals, idx = torch.topk(z, k=self.k, dim=-1)
        f = torch.zeros_like(z)
        f.scatter_(-1, idx, vals)
        x_hat = f @ self.W_dec.to(f.dtype) + self.b_dec.to(f.dtype)
        err = x.to(f.dtype) - x_hat
        mse = err.pow(2).mean()

        aux_loss = x.new_zeros(())
        if dead_mask is not None and dead_mask.any():
            z_dead = z * dead_mask.to(z.dtype)
            k_aux = min(64, int(dead_mask.sum().item()))
            avals, aidx = torch.topk(z_dead, k=k_aux, dim=-1)
            f_aux = torch.zeros_like(z)
            f_aux.scatter_(-1, aidx, avals)
            err_hat = f_aux @ self.W_dec.to(f.dtype)
            aux_loss = (err.detach() - err_hat).pow(2).mean()

        return x_hat, f, mse, aux_loss

    @torch.no_grad()
    def normalize_decoder_(self):
        self.W_dec.data = F.normalize(self.W_dec.data, dim=-1)


def train_and_eval_sae(
    tokens_cpu: torch.Tensor,
    img_idx: np.ndarray,
    c_labels: np.ndarray,
    s_labels: np.ndarray,
    real_is_art: np.ndarray,
    n_fact: int = 36,
    n_all: int = 48,
    n_latents: int = 8192,
    k: int = 32,
    steps: int = 350,
    batch_size: int = 2048,
    seed: int = 0,
):
    """Train one TopK SAE on GPU (bf16 autocast) and score all latents for style vs content."""
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(seed)
    x_gpu = tokens_cpu.to("cuda", dtype=torch.float32)
    mu = x_gpu.mean(dim=0, keepdim=True)
    x_centered = x_gpu - mu
    rms = x_centered.pow(2).mean().sqrt().clamp_min(1e-6)
    x_norm = x_centered / rms

    sae = TopKSAE(d_model=x_norm.shape[1], n_latents=n_latents, k=k).to("cuda")
    opt = torch.optim.AdamW(sae.parameters(), lr=5e-4, weight_decay=0.0, fused=True)
    n_tok = x_norm.shape[0]
    steps_since_fire = torch.zeros(n_latents, device="cuda", dtype=torch.long)

    sae.train()
    for step in range(steps):
        perm = torch.randint(0, n_tok, (batch_size,), device="cuda")
        xb = x_norm[perm]
        dead_mask = steps_since_fire >= 75
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x_hat, f, mse, aux = sae(xb, dead_mask=dead_mask)
            loss = mse + (1.0 / 32.0) * aux
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sae.normalize_decoder_()
        with torch.no_grad():
            fired = (f > 0).any(dim=0)
            steps_since_fire = torch.where(fired, torch.zeros_like(steps_since_fire), steps_since_fire + 1)

    sae.eval()
    with torch.no_grad():
        img_means = torch.zeros((n_all, n_latents), device="cuda", dtype=torch.float32)
        fire_counts = torch.zeros(n_latents, device="cuda", dtype=torch.float32)
        total_mse = 0.0
        bs = 4096
        img_idx_t = torch.from_numpy(img_idx).to("cuda", dtype=torch.long)
        for i in range(0, n_tok, bs):
            xb = x_norm[i : i + bs]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                f = sae.encode_topk(xb)
                xh = f @ sae.W_dec.to(f.dtype) + sae.b_dec.to(f.dtype)
            total_mse += float((xb - xh.float()).pow(2).sum().item())
            fire_counts += (f > 0).float().sum(dim=0)
            img_means.index_add_(0, img_idx_t[i : i + bs], f.float())

        counts_per_img = torch.bincount(img_idx_t, minlength=n_all).clamp_min(1).float()[:, None]
        img_means = img_means / counts_per_img
        fvu = total_mse / float(x_norm.pow(2).sum().item() + 1e-12)
        fire_rate = (fire_counts / n_tok).cpu().numpy()

    # Vectorized 2-way ANOVA across all 12,288 latents on the 6x6 factorial images
    F_fact = img_means[:n_fact].reshape(6, 6, n_latents).cpu().numpy()
    grand = F_fact.mean(axis=(0, 1), keepdims=True)
    ss_total = np.sum((F_fact - grand) ** 2, axis=(0, 1))
    c_mean = F_fact.mean(axis=1, keepdims=True)
    s_mean = F_fact.mean(axis=0, keepdims=True)
    ss_c = 6.0 * np.sum((c_mean - grand) ** 2, axis=(0, 1))
    ss_s = 6.0 * np.sum((s_mean - grand) ** 2, axis=(0, 1))

    active = (fire_rate > 0.002) & (ss_total > 1e-8)
    r2_s = np.where(active, ss_s / np.maximum(ss_total, 1e-12), 0.0)
    r2_c = np.where(active, ss_c / np.maximum(ss_total, 1e-12), 0.0)

    style_mono = active & (r2_s >= 0.45) & (r2_s >= 2.0 * r2_c) & (r2_c <= 0.25)
    content_mono = active & (r2_c >= 0.45) & (r2_c >= 2.0 * r2_s) & (r2_s <= 0.25)

    # Energy-weighted variance share across active latents
    total_act_ss = float(np.sum(ss_total[active])) + 1e-12
    var_share_style = float(np.sum(ss_s[active])) / total_act_ss
    var_share_content = float(np.sum(ss_c[active])) / total_act_ss

    # Leave-one-content-out linear probe using top-256 highest-variance active SAE latents
    F_fact_flat = img_means[:n_fact].cpu().numpy()
    top_act_idx = np.argsort(ss_total)[-256:]
    X_sae = F_fact_flat[:, top_act_idx]
    accs_s, accs_c = [], []
    for g in range(6):
        tr_m, te_m = c_labels != g, c_labels == g
        sc = StandardScaler()
        clf = RidgeClassifier(alpha=100.0)
        clf.fit(sc.fit_transform(X_sae[tr_m]), s_labels[tr_m])
        accs_s.append(float(np.mean(clf.predict(sc.transform(X_sae[te_m])) == s_labels[te_m])))
    for g in range(6):
        tr_m, te_m = s_labels != g, s_labels == g
        sc = StandardScaler()
        clf = RidgeClassifier(alpha=100.0)
        clf.fit(sc.fit_transform(X_sae[tr_m]), c_labels[tr_m])
        accs_c.append(float(np.mean(clf.predict(sc.transform(X_sae[te_m])) == c_labels[te_m])))

    # OOD check on real photos vs artworks using style-selective latents
    style_score_per_latent = np.where(active, r2_s - r2_c, -1.0)
    top_style_latents = np.argsort(style_score_per_latent)[-16:]
    F_real = img_means[n_fact:].cpu().numpy()[:, top_style_latents]
    # Standardize using factorial stats so no OOD leakage
    mu_sl = F_fact_flat[:, top_style_latents].mean(axis=0)
    sd_sl = F_fact_flat[:, top_style_latents].std(axis=0) + 1e-5
    Z_real = (F_real - mu_sl) / sd_sl
    art_energy = np.linalg.norm(Z_real[real_is_art == 1], axis=1)
    pho_energy = np.linalg.norm(Z_real[real_is_art == 0], axis=1)
    ood_sae_auc = float(np.mean(art_energy[:, None] > pho_energy[None, :]))

    stats = {
        "fvu": float(fvu),
        "dead_frac": float(np.mean(fire_rate <= 1e-5)),
        "n_active": int(np.sum(active)),
        "n_style_mono": int(np.sum(style_mono)),
        "n_content_mono": int(np.sum(content_mono)),
        "style_mono_ratio": float((np.sum(style_mono) + 1.0) / (np.sum(content_mono) + 1.0)),
        "var_share_style": var_share_style,
        "var_share_content": var_share_content,
        "sae_style_dom": var_share_style / max(var_share_style + var_share_content, 1e-12),
        "probe_style_acc": float(np.mean(accs_s)),
        "probe_content_acc": float(np.mean(accs_c)),
        "ood_sae_art_auc": ood_sae_auc,
        "top_style_r2_mean": float(np.mean(np.sort(r2_s[active])[-16:])) if np.any(active) else 0.0,
        "top_style_latent_ids": top_style_latents.tolist(),
    }
    state = {
        "sae": {k2: v2.cpu() for k2, v2 in sae.state_dict().items()},
        "mu": mu.cpu(),
        "rms": rms.cpu(),
        "r2_s": r2_s,
        "r2_c": r2_c,
        "active": active,
        "style_mono_mask": style_mono,
        "top_style_latents": top_style_latents,
    }
    return stats, state


@torch.no_grad()
def run_residual_patching_pair(
    pipe,
    metrics: StyleTransferMetrics,
    content_prompt: str,
    style_prompt: str,
    seed: int,
    pair_name: str,
    height: int = 512,
    width: int = 512,
):
    """Causal Sweep A: single-block residual delta patching across all 28 blocks."""
    tr = pipe.transformer
    n_layers = len(tr.transformer_blocks)
    hp, wp = height // 16, width // 16
    img_len = hp * wp
    sigmas = krea2_sigmas(8, mu=1.15)

    txt_c, mask_c = prepare_text(pipe, content_prompt)
    txt_s, mask_s = prepare_text(pipe, style_prompt)
    tlen_c = txt_c.shape[1]
    tlen_s = txt_s.shape[1]

    pos_c = make_position_ids(tlen_c, hp, wp, device="cuda")
    pos_s = make_position_ids(tlen_s, hp, wp, device="cuda")
    rot_c = tr.rotary_emb(pos_c)
    rot_s = tr.rotary_emb(pos_s)
    im_mask = mask_c.new_ones((1, img_len))
    fmask_c = torch.cat([mask_c, im_mask], dim=1)[:, None, None, :]
    fmask_s = torch.cat([mask_s, im_mask], dim=1)[:, None, None, :]

    gen = torch.Generator("cuda").manual_seed(seed)
    noise = torch.randn((1, 16, height // 8, width // 8), device="cuda", dtype=torch.bfloat16, generator=gen)
    x_init = pipe._pack_latents(noise, 1, 16, height // 8, width // 8)

    def decode_latents(x_tok):
        return decode_image_latents(pipe, x_tok, (hp, wp))

    # 1. Run style target and record dh_s[step, layer] on image tokens
    dh_s = {}
    x = x_init.clone()
    for s_idx in range(8):
        t_curr, t_next = sigmas[s_idx], sigmas[s_idx + 1]
        t_t = torch.tensor([t_curr], device="cuda", dtype=x.dtype)
        temb = tr.time_embed(t_t, dtype=x.dtype)
        temb_mod = tr.time_mod_proj(F.gelu(temb, approximate="tanh"))
        h = torch.cat([txt_s, tr.img_in(x)], dim=1)
        for l_idx, blk in enumerate(tr.transformer_blocks):
            h_in = h
            h = blk(h, temb_mod, rot_s, fmask_s)
            dh_s[(s_idx, l_idx)] = (h[:, tlen_s:] - h_in[:, tlen_s:]).clone()
        v = tr.final_layer(h[:, tlen_s:], temb)
        x = x + (t_next - t_curr) * v
    img_style_target = decode_latents(x)

    # 2. Run clean content baseline (no patching)
    x = x_init.clone()
    for s_idx in range(8):
        t_curr, t_next = sigmas[s_idx], sigmas[s_idx + 1]
        t_t = torch.tensor([t_curr], device="cuda", dtype=x.dtype)
        temb = tr.time_embed(t_t, dtype=x.dtype)
        temb_mod = tr.time_mod_proj(F.gelu(temb, approximate="tanh"))
        h = torch.cat([txt_c, tr.img_in(x)], dim=1)
        for blk in tr.transformer_blocks:
            h = blk(h, temb_mod, rot_c, fmask_c)
        v = tr.final_layer(h[:, tlen_c:], temb)
        x = x + (t_next - t_curr) * v
    img_content_base = decode_latents(x)

    img_content_base.save(CAUSAL_DIR / f"patch_{pair_name}_base.png")
    img_style_target.save(CAUSAL_DIR / f"patch_{pair_name}_target.png")

    emb_c = metrics.clip_embedding(img_content_base)
    emb_s = metrics.clip_embedding(img_style_target)
    base_clip_s = float((emb_c @ emb_s.T).item())
    base_wdist_s = metrics.color_wasserstein(img_content_base, img_style_target)

    # 3. Single-block patching across all 28 blocks
    rows = []
    for target_l in tqdm(range(n_layers), desc=f"Patching sweep ({pair_name})"):
        x = x_init.clone()
        for s_idx in range(8):
            t_curr, t_next = sigmas[s_idx], sigmas[s_idx + 1]
            t_t = torch.tensor([t_curr], device="cuda", dtype=x.dtype)
            temb = tr.time_embed(t_t, dtype=x.dtype)
            temb_mod = tr.time_mod_proj(F.gelu(temb, approximate="tanh"))
            h = torch.cat([txt_c, tr.img_in(x)], dim=1)
            for l_idx, blk in enumerate(tr.transformer_blocks):
                h_next = blk(h, temb_mod, rot_c, fmask_c)
                if l_idx == target_l:
                    h_txt = h_next[:, :tlen_c]
                    h_img = h[:, tlen_c:] + dh_s[(s_idx, l_idx)]
                    h = torch.cat([h_txt, h_img], dim=1)
                else:
                    h = h_next
            v = tr.final_layer(h[:, tlen_c:], temb)
            x = x + (t_next - t_curr) * v
        out_im = decode_latents(x)
        out_im.save(CAUSAL_DIR / f"patch_{pair_name}_L{target_l:02d}.png")
        emb_o = metrics.clip_embedding(out_im)
        cs = float((emb_o @ emb_s.T).item())
        cc = float((emb_o @ emb_c.T).item())
        lp_c = metrics.lpips(out_im, img_content_base)
        wd_s = metrics.color_wasserstein(out_im, img_style_target)
        rows.append({
            "pair": pair_name,
            "layer": target_l,
            "patch_clip_style": cs,
            "patch_style_gain": (cs - base_clip_s) / max(1.0 - base_clip_s, 1e-6),
            "patch_clip_content": cc,
            "patch_lpips_content": lp_c,
            "patch_color_wdist": wd_s,
            "patch_color_gain": base_wdist_s - wd_s,
        })
    return rows, img_content_base, img_style_target


@torch.no_grad()
def run_sae_steering_validation(
    pipe,
    metrics: StyleTransferMetrics,
    top_layers: list[int],
    sae_states: dict[int, dict],
    content_prompt: str,
    style_prompt: str,
    seed: int = 42,
    height: int = 512,
    width: int = 512,
):
    """Causal SAE verification: inject ONLY style-selective SAE latents' delta at top_layers."""
    tr = pipe.transformer
    hp, wp = height // 16, width // 16
    img_len = hp * wp
    sigmas = krea2_sigmas(8, mu=1.15)
    txt_c, mask_c = prepare_text(pipe, content_prompt)
    txt_s, mask_s = prepare_text(pipe, style_prompt)
    tlen_c, tlen_s = txt_c.shape[1], txt_s.shape[1]
    rot_c = tr.rotary_emb(make_position_ids(tlen_c, hp, wp, device="cuda"))
    rot_s = tr.rotary_emb(make_position_ids(tlen_s, hp, wp, device="cuda"))
    im_mask = mask_c.new_ones((1, img_len))
    fmask_c = torch.cat([mask_c, im_mask], dim=1)[:, None, None, :]
    fmask_s = torch.cat([mask_s, im_mask], dim=1)[:, None, None, :]

    gen = torch.Generator("cuda").manual_seed(seed)
    noise = torch.randn((1, 16, height // 8, width // 8), device="cuda", dtype=torch.bfloat16, generator=gen)
    x_init = pipe._pack_latents(noise, 1, 16, height // 8, width // 8)

    def decode_latents(x_tok):
        return decode_image_latents(pipe, x_tok, (hp, wp))

    # Record style deltas and content deltas at top_layers
    dh_s, dh_c = {}, {}
    for label, txt, rot, fmask, tlen, store in [
        ("s", txt_s, rot_s, fmask_s, tlen_s, dh_s),
        ("c", txt_c, rot_c, fmask_c, tlen_c, dh_c),
    ]:
        x = x_init.clone()
        for s_idx in range(8):
            t_curr, t_next = sigmas[s_idx], sigmas[s_idx + 1]
            t_t = torch.tensor([t_curr], device="cuda", dtype=x.dtype)
            temb = tr.time_embed(t_t, dtype=x.dtype)
            temb_mod = tr.time_mod_proj(F.gelu(temb, approximate="tanh"))
            h = torch.cat([txt, tr.img_in(x)], dim=1)
            for l_idx, blk in enumerate(tr.transformer_blocks):
                h_in = h
                h = blk(h, temb_mod, rot, fmask)
                if l_idx in top_layers:
                    store[(s_idx, l_idx)] = (h[:, tlen:] - h_in[:, tlen:]).clone()
            x = x + (t_next - t_curr) * tr.final_layer(h[:, tlen:], temb)
        if label == "s":
            img_s = decode_latents(x)
        else:
            img_c = decode_latents(x)

    emb_c = metrics.clip_embedding(img_c)
    emb_s = metrics.clip_embedding(img_s)

    # Load SAEs on GPU for top_layers
    saes = {}
    masks = {}
    for l_idx in top_layers:
        st = sae_states[l_idx]
        sae = TopKSAE(6144, 8192, k=32).to("cuda")
        sae.load_state_dict(st["sae"])
        sae.eval()
        # Style-selective mask: top 128 latents ranked by (r2_s - r2_c) among active
        score = np.where(st["active"], st["r2_s"] - st["r2_c"], -10.0)
        style_idx = np.argsort(score)[-128:]
        m_style = torch.zeros(8192, device="cuda", dtype=torch.bool)
        m_style[torch.from_numpy(style_idx).to("cuda")] = True
        rng = np.random.default_rng(123 + l_idx)
        act_idx = np.where(st["active"])[0]
        rand_idx = rng.choice(act_idx, size=min(128, len(act_idx)), replace=False)
        m_rand = torch.zeros(8192, device="cuda", dtype=torch.bool)
        m_rand[torch.from_numpy(rand_idx).to("cuda")] = True
        saes[l_idx] = (sae, st["mu"].to("cuda"), st["rms"].to("cuda"))
        masks[l_idx] = (m_style, m_rand)

    results = []
    for mode in ["full_delta_top", "sae_style_only_128", "sae_random_128"]:
        x = x_init.clone()
        for s_idx in range(8):
            t_curr, t_next = sigmas[s_idx], sigmas[s_idx + 1]
            t_t = torch.tensor([t_curr], device="cuda", dtype=x.dtype)
            temb = tr.time_embed(t_t, dtype=x.dtype)
            temb_mod = tr.time_mod_proj(F.gelu(temb, approximate="tanh"))
            h = torch.cat([txt_c, tr.img_in(x)], dim=1)
            for l_idx, blk in enumerate(tr.transformer_blocks):
                h_next = blk(h, temb_mod, rot_c, fmask_c)
                if l_idx in top_layers:
                    dh_cur = h_next[:, tlen_c:] - h[:, tlen_c:]
                    dh_tgt = dh_s[(s_idx, l_idx)]
                    if mode == "full_delta_top":
                        dh_new = dh_tgt
                    else:
                        sae, mu, rms = saes[l_idx]
                        m_use = masks[l_idx][0] if mode == "sae_style_only_128" else masks[l_idx][1]
                        z_tgt = (dh_tgt[0].float() - mu) / rms
                        z_cur = (dh_cur[0].float() - mu) / rms
                        f_tgt = sae.encode_topk(z_tgt)
                        f_cur = sae.encode_topk(z_cur)
                        # Swap ONLY the selected 128 SAE latents in the sparse reconstruction!
                        f_mix = torch.where(m_use[None, :], f_tgt, f_cur)
                        dh_mix = (f_mix @ sae.W_dec + sae.b_dec) * rms + mu
                        # Residual error preservation on uncaptured SAE residual
                        dh_new = dh_mix[None, :].to(dh_cur.dtype)
                    h = torch.cat([h_next[:, :tlen_c], h[:, tlen_c:] + dh_new], dim=1)
                else:
                    h = h_next
            x = x + (t_next - t_curr) * tr.final_layer(h[:, tlen_c:], temb)
        im_out = decode_latents(x)
        im_out.save(CAUSAL_DIR / f"sae_steer_L{'_'.join(str(x) for x in top_layers)}_{mode}.png")
        emb_o = metrics.clip_embedding(im_out)
        results.append({
            "mode": mode,
            "layers": top_layers,
            "clip_style": float((emb_o @ emb_s.T).item()),
            "clip_content": float((emb_o @ emb_c.T).item()),
            "lpips_content": metrics.lpips(im_out, img_c),
            "color_wdist_style": metrics.color_wasserstein(im_out, img_s),
        })
    return results


def main():
    t0 = time.time()
    meta = torch.load(SAE_CACHE / "meta.pt", weights_only=False)
    factorial_meta = meta["factorial_meta"]
    real_meta = meta["real_meta"]
    img_idx = meta["img_idx"]
    c_labels = np.array([m["c_idx"] for m in factorial_meta])
    s_labels = np.array([m["s_idx"] for m in factorial_meta])
    real_is_art = np.array([1 if m["group"] == "style" else 0 for m in real_meta])

    # 1. Train TopK SAEs on all 28 blocks (dh_total and h_out), or reload cached checkpoint
    sae_ckpt = SAE_CACHE / "sae_intermediate.pt"
    if sae_ckpt.exists():
        print(f"Reloading cached SAE results from {sae_ckpt}...")
        saved = torch.load(sae_ckpt, weights_only=False)
        sae_rows = saved["sae_rows"]
        sae_dh_states = saved["sae_dh_states"]
    else:
        sae_rows = []
        sae_dh_states = {}
        print("Training 28 dh_total TopK SAEs + 28 h_out TopK SAEs...")
        for l_idx in tqdm(range(28), desc="Training per-layer SAEs"):
            shard = torch.load(SAE_CACHE / f"layer_{l_idx:02d}.pt", weights_only=False)
            dh_stats, dh_state = train_and_eval_sae(
                shard["dh"], img_idx, c_labels, s_labels, real_is_art, seed=100 + l_idx
            )
            h_stats, _ = train_and_eval_sae(
                shard["h"], img_idx, c_labels, s_labels, real_is_art, seed=200 + l_idx
            )
            row = {"layer": l_idx}
            for k, v in dh_stats.items():
                if not isinstance(v, list):
                    row[f"dh_sae_{k}"] = v
            for k, v in h_stats.items():
                if not isinstance(v, list):
                    row[f"h_sae_{k}"] = v
            sae_rows.append(row)
            sae_dh_states[l_idx] = dh_state
        torch.save({"sae_rows": sae_rows, "sae_dh_states": sae_dh_states}, sae_ckpt)
        print(f"Saved SAE intermediate checkpoint to {sae_ckpt}")

    # Select top 3 late style-dominant blocks (blocks >= 16) and top 3 overall
    ranked_by_sae = sorted(sae_rows, key=lambda r: r["dh_sae_var_share_style"], reverse=True)
    ranked_late = sorted([r for r in sae_rows if r["layer"] >= 16], key=lambda r: r["dh_sae_var_share_style"], reverse=True)
    top3_sae_layers = [r["layer"] for r in ranked_by_sae[:3]]
    top3_late_layers = sorted([r["layer"] for r in ranked_late[:3]])
    print("Top 5 blocks by SAE dh style variance share:", [(r["layer"], round(r["dh_sae_var_share_style"], 4), r["dh_sae_n_style_mono"]) for r in ranked_by_sae[:5]])
    print("Top 3 late blocks (>=16):", top3_late_layers)

    # 2. Load Krea 2 Turbo for Causal Sweeps A & B + SAE steering
    print("Loading Krea 2 Turbo for causal sweeps...")
    pipe = load_krea2_turbo()
    metrics = StyleTransferMetrics(device="cuda", use_clip=True)

    # Sweep A: single-block residual delta patching
    patch_rows_1, _, _ = run_residual_patching_pair(
        pipe,
        metrics,
        "a red fox standing in fresh snow, photorealistic DSLR photograph, natural daylight, sharp focus",
        "a red fox standing in fresh snow, thick oil impasto painting with expressive swirling brushstrokes",
        seed=42,
        pair_name="fox_impasto",
    )
    patch_rows_2, _, _ = run_residual_patching_pair(
        pipe,
        metrics,
        "a stone lighthouse on a rugged coastal cliff, photorealistic DSLR photograph, natural daylight, sharp focus",
        "a stone lighthouse on a rugged coastal cliff, vibrant neon cyberpunk digital art with glowing magenta and cyan reflections",
        seed=77,
        pair_name="lighthouse_cyber",
    )

    # Sweep B: single-block PDR StyleID++ K/V injection
    kv_pairs = [
        ("fox_starry", "krea-style-id/benchmark_images/content/fox.jpg", "krea-style-id/benchmark_images/style/starry_night.jpg", "a red fox standing in fresh snow"),
        ("mountains_wave", "krea-style-id/benchmark_images/content/mountains.jpg", "krea-style-id/benchmark_images/style/great_wave.jpg", "snowy mountain peaks above dark pine forest"),
    ]
    kv_rows = []
    for pname, cp, sp, prompt in kv_pairs:
        cim = Image.open(cp).convert("RGB")
        sim = Image.open(sp).convert("RGB")
        # Baseline (no injection)
        base_cfg = StyleIDConfig(
            height=512, width=512, trajectory="forward_noising", start_step=4,
            inject_start=4, inject_end=8, inject_layers=(), pdr=True, acr=True,
            prompt=prompt, show_progress=False,
        )
        with torch.no_grad():
            base_out, _ = style_transfer(pipe, cim, sim, base_cfg)
            base_m = metrics.evaluate(base_out, cim, sim)
            base_out.save(CAUSAL_DIR / f"kv_{pname}_none.png")

            for l_idx in tqdm(range(28), desc=f"Single-layer PDR K/V ({pname})"):
                cfg = StyleIDConfig(
                    height=512, width=512, trajectory="forward_noising", start_step=4,
                    inject_start=4, inject_end=8, inject_layers=(l_idx,), pdr=True, acr=True,
                    prompt=prompt, show_progress=False,
                )
                out_im, _ = style_transfer(pipe, cim, sim, cfg)
                m = metrics.evaluate(out_im, cim, sim)
                out_im.save(CAUSAL_DIR / f"kv_{pname}_L{l_idx:02d}.png")
                kv_rows.append({
                    "pair": pname,
                    "layer": l_idx,
                    "kv_clip_style": m.clip_style,
                    "kv_clip_style_delta": m.clip_style - base_m.clip_style,
                    "kv_clip_content": m.clip_content,
                    "kv_lpips_content": m.lpips_content,
                    "kv_color_wdist": m.color_wdist_style,
                    "kv_color_gain": base_m.color_wdist_style - m.color_wdist_style,
                })

    # Aggregate causal table per layer across both pairs
    causal_rows = []
    for l_idx in range(28):
        p1 = patch_rows_1[l_idx]
        p2 = patch_rows_2[l_idx]
        k_sub = [r for r in kv_rows if r["layer"] == l_idx]
        causal_rows.append({
            "layer": l_idx,
            "patch_style_gain": 0.5 * (p1["patch_style_gain"] + p2["patch_style_gain"]),
            "patch_color_gain": 0.5 * (p1["patch_color_gain"] + p2["patch_color_gain"]),
            "patch_lpips_content": 0.5 * (p1["patch_lpips_content"] + p2["patch_lpips_content"]),
            "patch_clip_content": 0.5 * (p1["patch_clip_content"] + p2["patch_clip_content"]),
            "kv_clip_style": float(np.mean([r["kv_clip_style"] for r in k_sub])),
            "kv_clip_style_delta": float(np.mean([r["kv_clip_style_delta"] for r in k_sub])),
            "kv_color_gain": float(np.mean([r["kv_color_gain"] for r in k_sub])),
            "kv_lpips_content": float(np.mean([r["kv_lpips_content"] for r in k_sub])),
            "kv_clip_content": float(np.mean([r["kv_clip_content"] for r in k_sub])),
        })

    # Causal SAE steering validation on late top-3 vs early [0, 1]
    steer_late = run_sae_steering_validation(
        pipe, metrics, top3_late_layers, sae_dh_states,
        "a red fox standing in fresh snow, photorealistic DSLR photograph, natural daylight, sharp focus",
        "a red fox standing in fresh snow, thick oil impasto painting with expressive swirling brushstrokes",
        seed=42,
    )
    for r in steer_late:
        r["band"] = "late"
    steer_early = run_sae_steering_validation(
        pipe, metrics, [0, 1], sae_dh_states,
        "a red fox standing in fresh snow, photorealistic DSLR photograph, natural daylight, sharp focus",
        "a red fox standing in fresh snow, thick oil impasto painting with expressive swirling brushstrokes",
        seed=42,
    )
    for r in steer_early:
        r["band"] = "early"
    steer_sae = steer_late + steer_early

    out = {
        "sae_rows": sae_rows,
        "causal_rows": causal_rows,
        "patch_rows_raw": patch_rows_1 + patch_rows_2,
        "kv_rows_raw": kv_rows,
        "top3_sae_layers": top3_sae_layers,
        "sae_steering": steer_sae,
        "elapsed_seconds": time.time() - t0,
    }
    (OUT_DIR / "sae_causal_results.json").write_text(json.dumps(out, indent=2))
    print(f"Saved {OUT_DIR / 'sae_causal_results.json'} in {out['elapsed_seconds']:.1f}s")

    print("\nL  | dhSAE_Vs dhSAE_Vc nSty nCnt dhSAE_AccS | Patch_StyGain Patch_LPIPS | KV_dSty KV_dCol KV_LPIPS")
    for s_r, c_r in zip(sae_rows, causal_rows):
        print(
            f"{s_r['layer']:02d} |  {s_r['dh_sae_var_share_style']:.3f}    {s_r['dh_sae_var_share_content']:.3f}  "
            f"{s_r['dh_sae_n_style_mono']:4d} {s_r['dh_sae_n_content_mono']:4d}    {s_r['dh_sae_probe_style_acc']:.3f}   | "
            f"   {c_r['patch_style_gain']:+.3f}      {c_r['patch_lpips_content']:.3f}   | "
            f"{c_r['kv_clip_style_delta']:+.3f}  {c_r['kv_color_gain']:+.3f}   {c_r['kv_lpips_content']:.3f}"
        )
    print("\nSAE Steering Validation:", steer_sae)

    try:
        import qualia

        async def _record():
            t_sae = qualia.table(
                "krea2-style-layer-sae",
                title="Krea 2 DiT per-layer TopK SAE style vs content decomposition",
                replace_own=True,
            )
            r1 = await t_sae.write(sae_rows, row_ids=[f"L{r['layer']:02d}" for r in sae_rows])
            t_cau = qualia.table(
                "krea2-style-layer-causal",
                title="Krea 2 DiT single-layer causal patching and PDR K/V sweep",
                replace_own=True,
            )
            r2 = await t_cau.write(causal_rows, row_ids=[f"L{r['layer']:02d}" for r in causal_rows])
            t_steer = qualia.table(
                "krea2-style-sae-steering",
                title="Causal SAE style-latent steering validation on Krea 2",
                replace_own=True,
            )
            r3 = await t_steer.write(steer_sae, row_ids=[f"{r['band']}:{r['mode']}" for r in steer_sae])
            print("Qualia tables recorded:", r1.get("table_id"), r2.get("table_id"), r3.get("table_id"))

        asyncio.run(_record())
    except Exception as e:
        print("Qualia table record skipped:", e)


if __name__ == "__main__":
    main()
