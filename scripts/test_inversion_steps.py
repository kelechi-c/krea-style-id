"""Test whether additional flow steps fix Krea 2 Turbo inversion fidelity."""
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

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT.parent / "outputs" / "controls"


def psnr(a, b):
    aa = np.asarray(a.resize((512, 512))).astype(np.float32) / 255
    bb = np.asarray(b.resize((512, 512))).astype(np.float32) / 255
    return -10 * math.log10(np.mean((aa-bb)**2)+1e-10)


def main():
    pipe = load_krea2_turbo()
    content = Image.open(ROOT / "benchmark_images/content/fox.jpg").convert("RGB")
    x0, hw = encode_image_latents(pipe, content, 512, 512)
    fused, mask = prepare_text(pipe, "")
    pos = make_position_ids(fused.shape[1], *hw)
    rotary = pipe.transformer.rotary_emb(pos)
    full_mask = torch.cat([mask, mask.new_ones((1, x0.shape[1]))], dim=1)[:, None, None, :]
    for steps in [8, 16, 28, 50]:
        sig = krea2_sigmas(steps, 1.15)
        for mode in ["euler", "fp3"]:
            x = x0.clone()
            for k in range(steps-1, -1, -1):
                lo, hi = sig[k+1], sig[k]
                dt = hi-lo
                if mode == "euler":
                    v = native_velocity(pipe, x, fused, full_mask, rotary, lo)
                    x = x + dt*v
                else:
                    est = x.clone()
                    for _ in range(3):
                        v = native_velocity(pipe, est, fused, full_mask, rotary, lo)
                        est = x + dt*v
                    x = est
            rec = x.clone()
            for k in range(steps):
                v = native_velocity(pipe, rec, fused, full_mask, rotary, sig[k])
                rec = rec + (sig[k+1]-sig[k])*v
            im = decode_image_latents(pipe, rec, hw)
            im.save(OUT / f"fox_recon_steps{steps}_{mode}.png")
            print(f"steps={steps} mode={mode}: latent_mse={F.mse_loss(rec.float(), x0.float()).item():.6f} PSNR={psnr(content, im):.3f}")


if __name__ == "__main__":
    main()
