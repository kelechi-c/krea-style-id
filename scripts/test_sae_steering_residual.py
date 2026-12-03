"""Residual-preserving causal SAE style steering check on cached per-block SAEs."""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from krea_style_id.loader import decode_image_latents, load_krea2_turbo
from krea_style_id.metrics import StyleTransferMetrics
from krea_style_id.styleid_pp import krea2_sigmas, make_position_ids, prepare_text

sys.path.insert(0, str(Path(__file__).resolve().parent))
from detect_style_layers_sae_causal import TopKSAE

OUT_DIR = Path("outputs/style_layers")
CAUSAL_DIR = OUT_DIR / "causal_samples"
SAE_CACHE = Path("/home/user/sae_cache")


@torch.no_grad()
def main():
    saved = torch.load(SAE_CACHE / "sae_intermediate.pt", weights_only=False)
    sae_dh_states = saved["sae_dh_states"]

    pipe = load_krea2_turbo()
    metrics = StyleTransferMetrics(device="cuda", use_clip=True)
    tr = pipe.transformer
    height = width = 512
    hp, wp = height // 16, width // 16
    img_len = hp * wp
    sigmas = krea2_sigmas(8, mu=1.15)

    content_prompt = "a red fox standing in fresh snow, photorealistic DSLR photograph, natural daylight, sharp focus"
    style_prompt = "a red fox standing in fresh snow, thick oil impasto painting with expressive swirling brushstrokes"
    txt_c, mask_c = prepare_text(pipe, content_prompt)
    txt_s, mask_s = prepare_text(pipe, style_prompt)
    tlen_c, tlen_s = txt_c.shape[1], txt_s.shape[1]
    rot_c = tr.rotary_emb(make_position_ids(tlen_c, hp, wp, device="cuda"))
    rot_s = tr.rotary_emb(make_position_ids(tlen_s, hp, wp, device="cuda"))
    im_mask = mask_c.new_ones((1, img_len))
    fmask_c = torch.cat([mask_c, im_mask], dim=1)[:, None, None, :]
    fmask_s = torch.cat([mask_s, im_mask], dim=1)[:, None, None, :]

    gen = torch.Generator("cuda").manual_seed(42)
    noise = torch.randn((1, 16, height // 8, width // 8), device="cuda", dtype=torch.bfloat16, generator=gen)
    x_init = pipe._pack_latents(noise, 1, 16, height // 8, width // 8)

    target_layers = [24, 25, 26, 27]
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
            if l_idx in target_layers:
                dh_s[(s_idx, l_idx)] = (h[:, tlen_s:] - h_in[:, tlen_s:]).clone()
        x = x + (t_next - t_curr) * tr.final_layer(h[:, tlen_s:], temb)
    img_s = decode_image_latents(pipe, x, (hp, wp))

    x = x_init.clone()
    for s_idx in range(8):
        t_curr, t_next = sigmas[s_idx], sigmas[s_idx + 1]
        t_t = torch.tensor([t_curr], device="cuda", dtype=x.dtype)
        temb = tr.time_embed(t_t, dtype=x.dtype)
        temb_mod = tr.time_mod_proj(F.gelu(temb, approximate="tanh"))
        h = torch.cat([txt_c, tr.img_in(x)], dim=1)
        for blk in tr.transformer_blocks:
            h = blk(h, temb_mod, rot_c, fmask_c)
        x = x + (t_next - t_curr) * tr.final_layer(h[:, tlen_c:], temb)
    img_c = decode_image_latents(pipe, x, (hp, wp))

    emb_c = metrics.clip_embedding(img_c)
    emb_s = metrics.clip_embedding(img_s)
    base_clip_s = float((emb_c @ emb_s.T).item())

    saes, masks = {}, {}
    for l_idx in target_layers:
        st = sae_dh_states[l_idx]
        sae = TopKSAE(6144, 8192, k=32).to("cuda")
        sae.load_state_dict(st["sae"])
        sae.eval()
        m_style = torch.from_numpy(st["style_mono_mask"]).to("cuda")
        m_s_gt_c = torch.from_numpy(st["active"] & (st["r2_s"] > st["r2_c"])).to("cuda")
        m_c_gt_s = torch.from_numpy(st["active"] & (st["r2_c"] >= st["r2_s"])).to("cuda")
        n_s = int(m_style.sum().item())
        act_idx = np.where(st["active"])[0]
        rng = np.random.default_rng(900 + l_idx)
        rand_idx = rng.choice(act_idx, size=min(n_s, len(act_idx)), replace=False)
        m_rand = torch.zeros(8192, device="cuda", dtype=torch.bool)
        m_rand[torch.from_numpy(rand_idx).to("cuda")] = True
        saes[l_idx] = (sae, st["mu"].to("cuda"), st["rms"].to("cuda"))
        masks[l_idx] = (m_style, m_rand, m_s_gt_c, m_c_gt_s)
        print(f"L{l_idx}: style_mono={n_s}, s>c={int(m_s_gt_c.sum())}, c>=s={int(m_c_gt_s.sum())}")

    modes = [
        "base_no_steer",
        "full_delta_24_27",
        "sae_all_24_27",
        "sae_style_gt_c_24_27",
        "sae_content_gt_s_24_27",
        "sae_style_mono_24_27",
        "sae_random_matched_24_27",
    ]
    results = []
    for mode in modes:
        x = x_init.clone()
        for s_idx in range(8):
            t_curr, t_next = sigmas[s_idx], sigmas[s_idx + 1]
            t_t = torch.tensor([t_curr], device="cuda", dtype=x.dtype)
            temb = tr.time_embed(t_t, dtype=x.dtype)
            temb_mod = tr.time_mod_proj(F.gelu(temb, approximate="tanh"))
            h = torch.cat([txt_c, tr.img_in(x)], dim=1)
            for l_idx, blk in enumerate(tr.transformer_blocks):
                h_next = blk(h, temb_mod, rot_c, fmask_c)
                if l_idx in target_layers and mode != "base_no_steer":
                    dh_cur = h_next[:, tlen_c:] - h[:, tlen_c:]
                    dh_tgt = dh_s[(s_idx, l_idx)]
                    if mode == "full_delta_24_27":
                        dh_new = dh_tgt
                    else:
                        sae, mu, rms = saes[l_idx]
                        z_cur = (dh_cur[0].float() - mu) / rms
                        z_tgt = (dh_tgt[0].float() - mu) / rms
                        f_cur = sae.encode_topk(z_cur)
                        f_tgt = sae.encode_topk(z_tgt)
                        rec_cur = (f_cur @ sae.W_dec + sae.b_dec) * rms + mu
                        err_cur = dh_cur[0].float() - rec_cur  # preserve unmodeled SAE residual
                        if mode == "sae_all_24_27":
                            f_mix = f_tgt
                        elif mode == "sae_style_gt_c_24_27":
                            f_mix = torch.where(masks[l_idx][2][None, :], f_tgt, f_cur)
                        elif mode == "sae_content_gt_s_24_27":
                            f_mix = torch.where(masks[l_idx][3][None, :], f_tgt, f_cur)
                        elif mode == "sae_style_mono_24_27":
                            f_mix = torch.where(masks[l_idx][0][None, :], f_tgt, f_cur)
                        else:
                            f_mix = torch.where(masks[l_idx][1][None, :], f_tgt, f_cur)
                        rec_mix = (f_mix @ sae.W_dec + sae.b_dec) * rms + mu
                        dh_new = (err_cur + rec_mix)[None, :].to(dh_cur.dtype)
                    h = torch.cat([h_next[:, :tlen_c], h[:, tlen_c:] + dh_new], dim=1)
                else:
                    h = h_next
            x = x + (t_next - t_curr) * tr.final_layer(h[:, tlen_c:], temb)
        im_out = decode_image_latents(pipe, x, (hp, wp))
        im_out.save(CAUSAL_DIR / f"steer2_{mode}.png")
        emb_o = metrics.clip_embedding(im_out)
        cs = float((emb_o @ emb_s.T).item())
        cc = float((emb_o @ emb_c.T).item())
        results.append({
            "mode": mode,
            "layers": target_layers,
            "clip_style": cs,
            "style_gain": (cs - base_clip_s) / max(1.0 - base_clip_s, 1e-6),
            "clip_content": cc,
            "lpips_content": metrics.lpips(im_out, img_c),
            "color_wdist_style": metrics.color_wasserstein(im_out, img_s),
        })

    for r in results:
        print(f"{r['mode']:26s} CLIP_sty={r['clip_style']:.4f} gain={r['style_gain']:+.4f} CLIP_cnt={r['clip_content']:.4f} LPIPS={r['lpips_content']:.4f} Wdist={r['color_wdist_style']:.4f}")

    data = json.loads((OUT_DIR / "sae_causal_results.json").read_text())
    data["sae_steering_v2"] = results
    (OUT_DIR / "sae_causal_results.json").write_text(json.dumps(data, indent=2))

    try:
        import qualia

        async def _rec():
            t = qualia.table(
                "krea2-style-sae-steering-v2",
                title="Residual-preserving causal SAE style steering on blocks 24-27",
                replace_own=True,
            )
            r = await t.write(results, row_ids=[x["mode"] for x in results])
            print("Recorded Qualia table:", r.get("table_id"))

        asyncio.run(_rec())
    except Exception as e:
        print("Qualia record skipped:", e)


if __name__ == "__main__":
    main()
