"""Measure convergence of exact Euler-inverse fixed-point iterations on Krea 2 Turbo."""
from __future__ import annotations
import math, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from krea_style_id.loader import load_krea2_turbo, encode_image_latents, decode_image_latents
from krea_style_id.styleid_pp import krea2_sigmas, make_position_ids, prepare_text, native_velocity


def psnr(a, b):
    aa = np.asarray(a).astype(np.float32) / 255
    bb = np.asarray(b).astype(np.float32) / 255
    return -10 * math.log10(np.mean((aa - bb) ** 2) + 1e-10)


def main():
    pipe = load_krea2_turbo()
    prompt = "a stone lighthouse on a rocky cliff overlooking turbulent ocean waves, realistic daylight photograph"
    img = pipe(prompt, num_inference_steps=8, height=512, width=512, guidance_scale=0.0,
               generator=torch.Generator("cuda").manual_seed(42)).images[0]
    x0, hw = encode_image_latents(pipe, img, 512, 512)
    fused, mask = prepare_text(pipe, "")
    pos = make_position_ids(fused.shape[1], *hw)
    rotary = pipe.transformer.rotary_emb(pos)
    full_mask = torch.cat([mask, mask.new_ones((1, x0.shape[1]))], dim=1)[:, None, None, :]
    sig = krea2_sigmas(8, 1.15)

    for n_iter, damping in [(2, 1.0), (3, 1.0), (5, 1.0), (8, 1.0), (12, 1.0), (8, 0.7), (12, 0.7), (16, 0.5)]:
        x = x0.clone()
        residuals = []
        for k in range(7, -1, -1):
            lo, hi = sig[k + 1], sig[k]
            dt = hi - lo
            target = x.clone()
            est = x.clone()
            for it in range(n_iter):
                v = native_velocity(pipe, est, fused, full_mask, rotary, lo)
                new_est = target + dt * v
                if it == n_iter - 1:
                    residuals.append(float(F.mse_loss(new_est.float(), est.float()).item()))
                est = torch.lerp(est, new_est, damping)
            x = est
        rec = x.clone()
        for k in range(8):
            v = native_velocity(pipe, rec, fused, full_mask, rotary, sig[k])
            rec = rec + (sig[k + 1] - sig[k]) * v
        im = decode_image_latents(pipe, rec, hw)
        im.save(f"outputs/diagnosis/convergence_fp{n_iter}_d{damping}.png")
        print(f"n_iter={n_iter:2d} damping={damping:.1f}: latent_mse={F.mse_loss(rec.float(), x0.float()).item():.6f} "
              f"PSNR={psnr(img, im):.3f} mean_step_residual={np.mean(residuals):.6f}")


if __name__ == "__main__":
    main()
