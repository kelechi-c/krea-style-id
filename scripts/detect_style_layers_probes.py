"""Part 1 of Krea 2 Turbo DiT style-layer detection:
- Generates a balanced 6-content x 6-style factorial dataset (36 images, independent seeds)
  plus evaluates the 12 real images in benchmark_images/.
- Runs prompt-free (empty prompt) forward passes at multiple noise levels (sigma ~ 0.76, 0.51, 0.31)
  to eliminate prompt-token leakage and isolate pure visual representations across all 28 blocks:
    * h_out (cumulative residual stream)
    * dh_total (block write: h_out - h_in)
    * dh_attn (pregate * attn_out)
    * dh_mlp (postgate * ff_out)
    * sigmoid gate activations
    * pre-RoPE K and V tensors
- Also traces text-conditioned generation dynamics (8 steps x 28 blocks) across the 36 prompts.
- Computes:
    * Exact two-way ANOVA variance decomposition (R2_style, R2_content, R2_interaction)
      on spatial means, channel stds (AdaIN stats), and low-rank Gram matrices.
    * Leave-one-content-out 6-way style linear probe & leave-one-style-out content probe.
    * Out-of-distribution separation on real Unsplash photos vs Wikimedia artworks.
    * 12-KV-group (48-head) GQA style specialization across layers.
- Saves token datasets per block to /home/user/sae_cache/ for Part 2 SAE training.
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.linear_model import RidgeClassifier
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from krea_style_id.loader import encode_image_latents, load_krea2_turbo
from krea_style_id.styleid_pp import krea2_sigmas, make_position_ids, prepare_text

OUT_DIR = Path("outputs/style_layers")
FACT_DIR = OUT_DIR / "factorial"
SAE_CACHE = Path("/home/user/sae_cache")
OUT_DIR.mkdir(parents=True, exist_ok=True)
FACT_DIR.mkdir(parents=True, exist_ok=True)
SAE_CACHE.mkdir(parents=True, exist_ok=True)

CONTENTS = [
    ("fox", "a red fox standing in fresh snow"),
    ("lighthouse", "a stone lighthouse on a rugged coastal cliff"),
    ("bicycle", "a vintage bicycle leaning against a brick wall"),
    ("teapot", "a ceramic teapot on a rustic wooden table"),
    ("sailboat", "a wooden sailing ship on calm ocean water"),
    ("cabin", "a small wooden cabin in a pine forest"),
]

STYLES = [
    ("photo", "photorealistic DSLR photograph, natural daylight, sharp focus"),
    ("impasto", "thick oil impasto painting with expressive swirling brushstrokes"),
    ("bauhaus", "flat geometric Bauhaus vector poster with bold primary shapes"),
    ("sumie", "traditional Japanese sumi-e black ink wash painting on textured rice paper"),
    ("cyberpunk", "vibrant neon cyberpunk digital art with glowing magenta and cyan reflections"),
    ("watercolor", "delicate botanical watercolor painting on cold-press paper"),
]


def two_way_anova_r2(feats: np.ndarray, n_c: int = 6, n_s: int = 6) -> dict[str, float]:
    """Exact variance decomposition for balanced C x S design.

    feats: shape (n_c, n_s, D)
    """
    x = feats.astype(np.float64)
    grand = x.mean(axis=(0, 1), keepdims=True)
    ss_total = float(np.sum((x - grand) ** 2))
    if ss_total <= 1e-12:
        return {"r2_style": 0.0, "r2_content": 0.0, "r2_inter": 0.0, "style_dom": 0.5, "ss_total": 0.0}
    c_mean = x.mean(axis=1, keepdims=True)
    s_mean = x.mean(axis=0, keepdims=True)
    ss_content = float(n_s * np.sum((c_mean - grand) ** 2))
    ss_style = float(n_c * np.sum((s_mean - grand) ** 2))
    ss_inter = max(0.0, ss_total - ss_content - ss_style)
    r2_s = ss_style / ss_total
    r2_c = ss_content / ss_total
    r2_i = ss_inter / ss_total
    return {
        "r2_style": r2_s,
        "r2_content": r2_c,
        "r2_inter": r2_i,
        "style_dom": r2_s / max(r2_s + r2_c, 1e-12),
        "ss_total": ss_total,
    }


def leave_one_group_out_probe(
    feats_flat: np.ndarray,
    y_target: np.ndarray,
    groups: np.ndarray,
    alpha: float = 100.0,
) -> float:
    """Linear RidgeClassifier accuracy under strict leave-one-group-out CV."""
    accs = []
    uniq_groups = np.unique(groups)
    for g in uniq_groups:
        tr_mask = groups != g
        te_mask = groups == g
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(feats_flat[tr_mask])
        X_te = scaler.transform(feats_flat[te_mask])
        clf = RidgeClassifier(alpha=alpha)
        clf.fit(X_tr, y_target[tr_mask])
        preds = clf.predict(X_te)
        accs.append(float(np.mean(preds == y_target[te_mask])))
    return float(np.mean(accs))


@torch.no_grad()
def forward_block_decomposed(
    blk,
    h: torch.Tensor,
    temb_mod: torch.Tensor,
    rotary_emb: tuple[torch.Tensor, torch.Tensor],
    full_attn_mask: torch.Tensor,
):
    """Exact Krea2TransformerBlock forward returning intermediate components."""
    modulation = temb_mod.unflatten(-1, (6, -1)) + blk.scale_shift_table
    prescale, preshift, pregate, postscale, postshift, postgate = modulation.unbind(-2)

    h_attn_in = (1.0 + prescale) * blk.norm1(h) + preshift
    attn = blk.attn
    gate_val = torch.sigmoid(attn.to_gate(h_attn_in).float())
    k_pre = attn.norm_k(attn.to_k(h_attn_in).unflatten(-1, (attn.num_kv_heads, attn.head_dim)))
    v_val = attn.to_v(h_attn_in).unflatten(-1, (attn.num_kv_heads, attn.head_dim))

    attn_out = attn(
        h_attn_in,
        attention_mask=full_attn_mask,
        image_rotary_emb=rotary_emb,
    )
    dh_attn = pregate * attn_out
    h_mid = h + dh_attn
    ff_out = blk.ff((1.0 + postscale) * blk.norm2(h_mid) + postshift)
    dh_mlp = postgate * ff_out
    h_out = h_mid + dh_mlp
    dh_total = h_out - h
    return h_out, dh_total, dh_attn, dh_mlp, gate_val, k_pre, v_val


def lowrank_gram_summary(toks: torch.Tensor, proj: torch.Tensor) -> np.ndarray:
    """Compute vectorized Gram matrix in a fixed random 48D subspace (48*49/2 = 1176 dims)."""
    # toks: (N, 6144), proj: (6144, 48)
    z = toks.float() @ proj
    z = (z - z.mean(dim=0, keepdim=True)) / (z.std(dim=0, keepdim=True) + 1e-5)
    gram = (z.T @ z) / max(1, z.shape[0])
    idx = torch.triu_indices(gram.shape[0], gram.shape[1], device=gram.device)
    return gram[idx[0], idx[1]].cpu().numpy()


@torch.no_grad()
def main():
    t0 = time.time()
    print("Loading Krea 2 Turbo...")
    pipe = load_krea2_turbo()
    tr = pipe.transformer
    n_layers = len(tr.transformer_blocks)
    height = width = 512
    hp, wp = height // 16, width // 16
    img_len = hp * wp

    # 1. Generate 6x6 factorial images (if not already present)
    factorial_meta = []
    pbar = tqdm(total=len(CONTENTS) * len(STYLES), desc="Factorial generation")
    for ci, (cname, ctext) in enumerate(CONTENTS):
        for si, (sname, stext) in enumerate(STYLES):
            seed = 1000 + ci * 10 + si
            img_path = FACT_DIR / f"{cname}__{sname}.png"
            prompt = f"{ctext}, {stext}"
            if not img_path.exists():
                gen = torch.Generator("cuda").manual_seed(seed)
                im = pipe(
                    prompt,
                    num_inference_steps=8,
                    height=height,
                    width=width,
                    guidance_scale=0.0,
                    generator=gen,
                ).images[0]
                im.save(img_path)
            factorial_meta.append({
                "idx": len(factorial_meta),
                "c_idx": ci,
                "s_idx": si,
                "content": cname,
                "style": sname,
                "prompt": prompt,
                "seed": seed,
                "path": str(img_path),
                "is_real": False,
            })
            pbar.update(1)
    pbar.close()

    # Load 12 real benchmark images as OOD validation set
    real_meta = []
    manifest_path = Path("krea-style-id/benchmark_images/manifest.json")
    manifest = json.loads(manifest_path.read_text())
    for item in manifest:
        p = Path("krea-style-id") / item["path"]
        real_meta.append({
            "idx": len(factorial_meta) + len(real_meta),
            "group": item["group"],
            "name": item["name"],
            "path": str(p),
            "is_real": True,
        })

    # Precompute empty prompt embedding (zero prompt leakage for visual probing)
    empty_txt, empty_mask = prepare_text(pipe, "")
    txt_len = empty_txt.shape[1]
    pos_ids = make_position_ids(txt_len, hp, wp, device="cuda")
    rotary_emb = tr.rotary_emb(pos_ids)
    img_mask = empty_mask.new_ones((1, img_len))
    full_attn_mask = torch.cat([empty_mask, img_mask], dim=1)[:, None, None, :]

    sigmas = krea2_sigmas(8, mu=1.15)
    # Probe 3 noise levels: early-mid (step 4, sigma=0.7595), mid-late (step 6, sigma=0.5128), late (step 7, sigma=0.3109)
    probe_steps = [4, 6, 7]

    # Fixed orthogonal random projection for Gram summary (deterministic)
    g_proj = torch.Generator("cuda").manual_seed(777)
    gram_proj = torch.randn((6144, 48), device="cuda", generator=g_proj) / math.sqrt(6144.0)

    # Token subset indices for SAE cache: 512 tokens per image per step (checkerboard-like deterministic stride-2)
    tok_sub_idx = torch.arange(0, img_len, 2, device="cuda")  # 512 tokens out of 1024

    # Allocate summary tensors on CPU for factorial images (36 images, 3 steps, 28 layers)
    n_fact = len(factorial_meta)
    n_real = len(real_meta)
    n_all = n_fact + n_real
    n_ps = len(probe_steps)

    summary_keys = ["h_mean", "h_std", "dh_mean", "dh_std", "attn_mean", "attn_std", "mlp_mean", "mlp_std", "gate_mean", "k_mean", "v_mean"]
    feats = {k: np.zeros((n_ps, n_layers, n_all, 6144 if k not in ("k_mean", "v_mean") else 12 * 128), dtype=np.float32) for k in summary_keys}
    gram_h = np.zeros((n_ps, n_layers, n_all, 48 * 49 // 2), dtype=np.float32)
    gram_dh = np.zeros((n_ps, n_layers, n_all, 48 * 49 // 2), dtype=np.float32)
    kv_group_h_mean = np.zeros((n_ps, n_layers, n_all, 12, 128), dtype=np.float32)
    kv_group_v_mean = np.zeros((n_ps, n_layers, n_all, 12, 128), dtype=np.float32)

    # SAE token cache buffers for steps 6 & 7 (48 images x 2 steps x 512 tokens = 49,152 tokens per layer)
    sae_steps = {6: 0, 7: 1}
    n_sae_tok = n_all * len(sae_steps) * len(tok_sub_idx)
    sae_dh_buf = [torch.empty((n_sae_tok, 6144), dtype=torch.bfloat16) for _ in range(n_layers)]
    sae_h_buf = [torch.empty((n_sae_tok, 6144), dtype=torch.bfloat16) for _ in range(n_layers)]
    sae_meta_img_idx = np.zeros((n_sae_tok,), dtype=np.int32)
    sae_meta_step = np.zeros((n_sae_tok,), dtype=np.int32)

    all_items = factorial_meta + real_meta
    print(f"Extracting visual representations across {n_all} images x {n_ps} sigmas...")
    tok_cursor = 0
    for item_idx, item in enumerate(tqdm(all_items, desc="Visual probe extraction")):
        im = Image.open(item["path"]).convert("RGB")
        x0, _ = encode_image_latents(pipe, im, height, width)
        # Fixed per-image noise so there is no shared-noise bias
        noise_gen = torch.Generator("cuda").manual_seed(5000 + item_idx)
        eps = torch.randn(x0.shape, device="cuda", dtype=x0.dtype, generator=noise_gen)

        for psi, s_idx in enumerate(probe_steps):
            sigma = sigmas[s_idx]
            x_t = ((1.0 - sigma) * x0.float() + sigma * eps.float()).to(x0.dtype)
            t_tensor = torch.tensor([sigma], device="cuda", dtype=x0.dtype)
            temb = tr.time_embed(t_tensor, dtype=x0.dtype)
            temb_mod = tr.time_mod_proj(F.gelu(temb, approximate="tanh"))
            h = torch.cat([empty_txt, tr.img_in(x_t)], dim=1)

            in_sae = s_idx in sae_steps
            n_sub = len(tok_sub_idx)

            for l_idx, blk in enumerate(tr.transformer_blocks):
                h, dh_total, dh_attn, dh_mlp, gate_val, k_pre, v_val = forward_block_decomposed(
                    blk, h, temb_mod, rotary_emb, full_attn_mask
                )
                hi = h[0, txt_len:]
                dhi = dh_total[0, txt_len:]
                dai = dh_attn[0, txt_len:]
                dmi = dh_mlp[0, txt_len:]
                gi = gate_val[0, txt_len:]
                ki = k_pre[0, txt_len:]  # (1024, 12, 128)
                vi = v_val[0, txt_len:]  # (1024, 12, 128)

                feats["h_mean"][psi, l_idx, item_idx] = hi.float().mean(dim=0).cpu().numpy()
                feats["h_std"][psi, l_idx, item_idx] = hi.float().std(dim=0).cpu().numpy()
                feats["dh_mean"][psi, l_idx, item_idx] = dhi.float().mean(dim=0).cpu().numpy()
                feats["dh_std"][psi, l_idx, item_idx] = dhi.float().std(dim=0).cpu().numpy()
                feats["attn_mean"][psi, l_idx, item_idx] = dai.float().mean(dim=0).cpu().numpy()
                feats["attn_std"][psi, l_idx, item_idx] = dai.float().std(dim=0).cpu().numpy()
                feats["mlp_mean"][psi, l_idx, item_idx] = dmi.float().mean(dim=0).cpu().numpy()
                feats["mlp_std"][psi, l_idx, item_idx] = dmi.float().std(dim=0).cpu().numpy()
                feats["gate_mean"][psi, l_idx, item_idx] = gi.float().mean(dim=0).cpu().numpy()
                feats["k_mean"][psi, l_idx, item_idx] = ki.float().mean(dim=0).reshape(-1).cpu().numpy()
                feats["v_mean"][psi, l_idx, item_idx] = vi.float().mean(dim=0).reshape(-1).cpu().numpy()
                kv_group_h_mean[psi, l_idx, item_idx] = ki.float().mean(dim=0).cpu().numpy()
                kv_group_v_mean[psi, l_idx, item_idx] = vi.float().mean(dim=0).cpu().numpy()

                gram_h[psi, l_idx, item_idx] = lowrank_gram_summary(hi, gram_proj)
                gram_dh[psi, l_idx, item_idx] = lowrank_gram_summary(dhi, gram_proj)

                if in_sae:
                    sae_dh_buf[l_idx][tok_cursor : tok_cursor + n_sub] = dhi[tok_sub_idx].cpu()
                    sae_h_buf[l_idx][tok_cursor : tok_cursor + n_sub] = hi[tok_sub_idx].cpu()

            if in_sae:
                sae_meta_img_idx[tok_cursor : tok_cursor + n_sub] = item_idx
                sae_meta_step[tok_cursor : tok_cursor + n_sub] = s_idx
                tok_cursor += n_sub

    assert tok_cursor == n_sae_tok, f"tok_cursor {tok_cursor} != {n_sae_tok}"

    print("Saving per-layer SAE token shards to /home/user/sae_cache/...")
    meta_sae = {
        "factorial_meta": factorial_meta,
        "real_meta": real_meta,
        "img_idx": sae_meta_img_idx,
        "step": sae_meta_step,
        "contents": [c[0] for c in CONTENTS],
        "styles": [s[0] for s in STYLES],
    }
    torch.save(meta_sae, SAE_CACHE / "meta.pt")
    for l_idx in tqdm(range(n_layers), desc="Saving SAE layer shards"):
        torch.save(
            {"dh": sae_dh_buf[l_idx], "h": sae_h_buf[l_idx]},
            SAE_CACHE / f"layer_{l_idx:02d}.pt",
        )
    del sae_dh_buf, sae_h_buf

    # 2. Also trace text-conditioned generation trajectory (8 steps x 28 blocks) on the 36 factorial prompts
    print("Tracing text-conditioned generation trajectory (8 steps x 28 blocks)...")
    traj_dh_mean = np.zeros((8, n_layers, n_fact, 6144), dtype=np.float32)
    traj_h_mean = np.zeros((8, n_layers, n_fact, 6144), dtype=np.float32)
    for item in tqdm(factorial_meta, desc="Prompted trajectory trace"):
        idx = item["idx"]
        fused_txt, p_mask = prepare_text(pipe, item["prompt"])
        tlen = fused_txt.shape[1]
        p_ids = make_position_ids(tlen, hp, wp, device="cuda")
        r_emb = tr.rotary_emb(p_ids)
        im_mask = p_mask.new_ones((1, img_len))
        f_mask = torch.cat([p_mask, im_mask], dim=1)[:, None, None, :]

        gen = torch.Generator("cuda").manual_seed(item["seed"])
        noise = torch.randn((1, 16, height // 8, width // 8), device="cuda", dtype=torch.bfloat16, generator=gen)
        x = pipe._pack_latents(noise, 1, 16, height // 8, width // 8)
        for s_idx in range(8):
            t_curr, t_next = sigmas[s_idx], sigmas[s_idx + 1]
            t_tensor = torch.tensor([t_curr], device="cuda", dtype=x.dtype)
            temb = tr.time_embed(t_tensor, dtype=x.dtype)
            temb_mod = tr.time_mod_proj(F.gelu(temb, approximate="tanh"))
            h = torch.cat([fused_txt, tr.img_in(x)], dim=1)
            for l_idx, blk in enumerate(tr.transformer_blocks):
                h_in = h
                h = blk(h, temb_mod, r_emb, f_mask)
                traj_h_mean[s_idx, l_idx, idx] = h[0, tlen:].float().mean(dim=0).cpu().numpy()
                traj_dh_mean[s_idx, l_idx, idx] = (h[0, tlen:] - h_in[0, tlen:]).float().mean(dim=0).cpu().numpy()
            vel = tr.final_layer(h[:, tlen:], temb)
            x = x + (t_next - t_curr) * vel

    # 3. Compute ANOVA R2, Leave-One-Group-Out Linear Probes, OOD photo-vs-art separation, and GQA KV specialization
    c_labels = np.array([m["c_idx"] for m in factorial_meta])
    s_labels = np.array([m["s_idx"] for m in factorial_meta])
    real_is_art = np.array([1 if m["group"] == "style" else 0 for m in real_meta])

    layer_rows = []
    traj_grid = []  # step x layer style R2 during generation

    # Compute step x layer trajectory R2
    for s_idx in range(8):
        for l_idx in range(n_layers):
            dh_grid = traj_dh_mean[s_idx, l_idx].reshape(6, 6, -1)
            h_grid = traj_h_mean[s_idx, l_idx].reshape(6, 6, -1)
            a_dh = two_way_anova_r2(dh_grid)
            a_h = two_way_anova_r2(h_grid)
            traj_grid.append({
                "step": s_idx,
                "sigma": float(sigmas[s_idx]),
                "layer": l_idx,
                "traj_dh_r2_style": a_dh["r2_style"],
                "traj_dh_r2_content": a_dh["r2_content"],
                "traj_dh_style_dom": a_dh["style_dom"],
                "traj_h_r2_style": a_h["r2_style"],
                "traj_h_r2_content": a_h["r2_content"],
                "traj_h_style_dom": a_h["style_dom"],
            })

    # Main per-layer table averaged/indexed at sigma=0.5128 (step 6, psi=1) and pooled across probe_steps
    psi_mid = 1  # step 6, sigma=0.5128
    gqa_rows = []

    print("Scoring linear probes, ANOVA variance decomposition, and GQA groups...")
    for l_idx in tqdm(range(n_layers), desc="Analyzing 28 layers"):
        # Multi-sigma pooled mean/std (or single mid sigma=0.5128 + mean across all 3 sigmas)
        def eval_rep(arr_3d: np.ndarray):
            # arr_3d: (n_ps, n_all, D)
            fact_mid = arr_3d[psi_mid, :n_fact]
            anova_mid = two_way_anova_r2(fact_mid.reshape(6, 6, -1))
            # Multi-sigma concatenated features for cross-validated probes
            fact_pool = np.mean(arr_3d[:, :n_fact], axis=0)
            anova_pool = two_way_anova_r2(fact_pool.reshape(6, 6, -1))
            acc_style = leave_one_group_out_probe(fact_pool, s_labels, c_labels)
            acc_content = leave_one_group_out_probe(fact_pool, c_labels, s_labels)
            return anova_mid, anova_pool, acc_style, acc_content

        h_m_mid, h_m_pool, h_acc_s, h_acc_c = eval_rep(feats["h_mean"][:, l_idx])
        h_s_mid, h_s_pool, h_std_acc_s, h_std_acc_c = eval_rep(feats["h_std"][:, l_idx])
        dh_m_mid, dh_m_pool, dh_acc_s, dh_acc_c = eval_rep(feats["dh_mean"][:, l_idx])
        dh_s_mid, dh_s_pool, dh_std_acc_s, dh_std_acc_c = eval_rep(feats["dh_std"][:, l_idx])
        at_m_mid, at_m_pool, at_acc_s, at_acc_c = eval_rep(feats["attn_mean"][:, l_idx])
        ml_m_mid, ml_m_pool, ml_acc_s, ml_acc_c = eval_rep(feats["mlp_mean"][:, l_idx])
        gt_m_mid, gt_m_pool, gt_acc_s, gt_acc_c = eval_rep(feats["gate_mean"][:, l_idx])
        k_m_mid, k_m_pool, k_acc_s, k_acc_c = eval_rep(feats["k_mean"][:, l_idx])
        v_m_mid, v_m_pool, v_acc_s, v_acc_c = eval_rep(feats["v_mean"][:, l_idx])
        gh_mid, gh_pool, gh_acc_s, gh_acc_c = eval_rep(gram_h[:, l_idx])
        gdh_mid, gdh_pool, gdh_acc_s, gdh_acc_c = eval_rep(gram_dh[:, l_idx])

        # OOD check on real benchmark images: Fisher separation ratio between 6 real photos and 6 artworks
        # in dh_mean and h_std
        real_dh = feats["dh_mean"][psi_mid, l_idx, n_fact:]
        mu_p = real_dh[real_is_art == 0].mean(axis=0)
        mu_a = real_dh[real_is_art == 1].mean(axis=0)
        between = float(np.sum((mu_a - mu_p) ** 2))
        within = float(
            np.mean(np.sum((real_dh[real_is_art == 0] - mu_p) ** 2, axis=1))
            + np.mean(np.sum((real_dh[real_is_art == 1] - mu_a) ** 2, axis=1))
        )
        ood_art_vs_photo_fisher = between / max(within, 1e-12)

        # Also: does the factorial "photo vs non-photo" direction transfer to real photos vs artworks?
        fact_pool_dh = np.mean(feats["dh_mean"][:, l_idx, :n_fact], axis=0)
        fact_photo_dir = fact_pool_dh[s_labels != 0].mean(axis=0) - fact_pool_dh[s_labels == 0].mean(axis=0)
        fact_photo_dir /= (np.linalg.norm(fact_photo_dir) + 1e-12)
        real_proj = feats["dh_mean"][psi_mid, l_idx, n_fact:] @ fact_photo_dir
        # AUC-like accuracy of art > photo using threshold at midpoint of means
        art_scores = real_proj[real_is_art == 1]
        pho_scores = real_proj[real_is_art == 0]
        ood_transfer_acc = float(np.mean(art_scores[:, None] > pho_scores[None, :]))

        # GQA 12-group style dominance on K_pre and V
        for g_idx in range(12):
            k_grp = np.mean(kv_group_h_mean[:, l_idx, :n_fact, g_idx, :], axis=0).reshape(6, 6, 128)
            v_grp = np.mean(kv_group_v_mean[:, l_idx, :n_fact, g_idx, :], axis=0).reshape(6, 6, 128)
            ak = two_way_anova_r2(k_grp)
            av = two_way_anova_r2(v_grp)
            gqa_rows.append({
                "layer": l_idx,
                "kv_group": g_idx,
                "k_r2_style": ak["r2_style"],
                "k_r2_content": ak["r2_content"],
                "k_style_dom": ak["style_dom"],
                "v_r2_style": av["r2_style"],
                "v_r2_content": av["r2_content"],
                "v_style_dom": av["style_dom"],
            })

        layer_rows.append({
            "layer": l_idx,
            # h_out (cumulative state)
            "h_r2_style": h_m_pool["r2_style"],
            "h_r2_content": h_m_pool["r2_content"],
            "h_style_dom": h_m_pool["style_dom"],
            "h_probe_style_acc": h_acc_s,
            "h_probe_content_acc": h_acc_c,
            # h_std (AdaIN channel variance in state)
            "h_std_r2_style": h_s_pool["r2_style"],
            "h_std_r2_content": h_s_pool["r2_content"],
            "h_std_probe_style_acc": h_std_acc_s,
            # dh_total (what block l actively writes)
            "dh_r2_style": dh_m_pool["r2_style"],
            "dh_r2_content": dh_m_pool["r2_content"],
            "dh_style_dom": dh_m_pool["style_dom"],
            "dh_probe_style_acc": dh_acc_s,
            "dh_probe_content_acc": dh_acc_c,
            "dh_std_r2_style": dh_s_pool["r2_style"],
            "dh_std_probe_style_acc": dh_std_acc_s,
            # attn vs mlp write
            "attn_r2_style": at_m_pool["r2_style"],
            "attn_r2_content": at_m_pool["r2_content"],
            "attn_style_dom": at_m_pool["style_dom"],
            "attn_probe_style_acc": at_acc_s,
            "mlp_r2_style": ml_m_pool["r2_style"],
            "mlp_r2_content": ml_m_pool["r2_content"],
            "mlp_style_dom": ml_m_pool["style_dom"],
            "mlp_probe_style_acc": ml_acc_s,
            # gate, K_pre, V, Gram
            "gate_r2_style": gt_m_pool["r2_style"],
            "gate_probe_style_acc": gt_acc_s,
            "k_r2_style": k_m_pool["r2_style"],
            "k_style_dom": k_m_pool["style_dom"],
            "k_probe_style_acc": k_acc_s,
            "v_r2_style": v_m_pool["r2_style"],
            "v_style_dom": v_m_pool["style_dom"],
            "v_probe_style_acc": v_acc_s,
            "gram_h_r2_style": gh_pool["r2_style"],
            "gram_h_probe_style_acc": gh_acc_s,
            "gram_dh_r2_style": gdh_pool["r2_style"],
            "gram_dh_probe_style_acc": gdh_acc_s,
            # OOD transfer to real benchmark photos vs artworks
            "ood_art_vs_photo_fisher": ood_art_vs_photo_fisher,
            "ood_art_vs_photo_auc": ood_transfer_acc,
        })

    out = {
        "probe_steps": probe_steps,
        "probe_sigmas": [sigmas[s] for s in probe_steps],
        "sigmas": sigmas,
        "contents": [c[0] for c in CONTENTS],
        "styles": [s[0] for s in STYLES],
        "layer_rows": layer_rows,
        "traj_grid": traj_grid,
        "gqa_rows": gqa_rows,
        "elapsed_seconds": time.time() - t0,
    }
    (OUT_DIR / "probe_results.json").write_text(json.dumps(out, indent=2))
    print(f"Saved {OUT_DIR / 'probe_results.json'} in {out['elapsed_seconds']:.1f}s")

    # Print quick summary table
    print("\nL  | h_R2s h_R2c h_AccS | dh_R2s dh_R2c dh_AccS dh_AccC | attn_R2s mlp_R2s | v_AccS gram_dh_AccS | OOD_AUC")
    for r in layer_rows:
        print(
            f"{r['layer']:02d} | {r['h_r2_style']:.3f} {r['h_r2_content']:.3f}  {r['h_probe_style_acc']:.3f} | "
            f" {r['dh_r2_style']:.3f}  {r['dh_r2_content']:.3f}   {r['dh_probe_style_acc']:.3f}   {r['dh_probe_content_acc']:.3f} | "
            f"   {r['attn_r2_style']:.3f}   {r['mlp_r2_style']:.3f} |  {r['v_probe_style_acc']:.3f}        {r['gram_dh_probe_style_acc']:.3f} |  {r['ood_art_vs_photo_auc']:.3f}"
        )

    # Record to Qualia runtime tables if available
    try:
        import qualia

        async def _record():
            t_probes = qualia.table(
                "krea2-style-layer-probes",
                title="Krea 2 DiT per-layer style vs content variance and probe accuracy",
                replace_own=True,
            )
            r1 = await t_probes.write(layer_rows, row_ids=[f"L{r['layer']:02d}" for r in layer_rows])
            t_traj = qualia.table(
                "krea2-style-traj-grid",
                title="Krea 2 DiT step-by-layer style vs content R2 during generation",
                replace_own=True,
            )
            r2 = await t_traj.write(traj_grid, row_ids=[f"S{r['step']}L{r['layer']:02d}" for r in traj_grid])
            t_gqa = qualia.table(
                "krea2-style-gqa-groups",
                title="Krea 2 DiT GQA KV-group style dominance per layer",
                replace_own=True,
            )
            r3 = await t_gqa.write(gqa_rows, row_ids=[f"L{r['layer']:02d}G{r['kv_group']:02d}" for r in gqa_rows])
            print("Qualia tables recorded:", r1.get("table_id"), r2.get("table_id"), r3.get("table_id"))

        asyncio.run(_record())
    except Exception as e:
        print("Qualia table record skipped:", e)


if __name__ == "__main__":
    main()
