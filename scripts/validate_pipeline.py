"""Validate custom Krea 2 forward loop against diffusers pipeline and test inversion fixes."""
from __future__ import annotations
import math, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from krea_style_id.loader import load_krea2_turbo, encode_image_latents, decode_image_latents
from krea_style_id.styleid_pp import krea2_sigmas, make_position_ids, prepare_text, native_velocity


def manual_generate(pipe, prompt, height, width, seed=42, steps=8):
    hp, wp = height // 16, width // 16
    img_len = hp * wp
    fused, mask = prepare_text(pipe, prompt)
    pos = make_position_ids(fused.shape[1], hp, wp)
    rotary = pipe.transformer.rotary_emb(pos)
    full_mask = torch.cat([mask, mask.new_ones((1, img_len))], dim=1)[:, None, None, :]
    sig = krea2_sigmas(steps, 1.15)
    # Match Krea2Pipeline.prepare_latents: sample unpacked latents, then pack.
    noise = torch.randn((1, 16, height // 8, width // 8), device="cuda", dtype=torch.bfloat16,
                        generator=torch.Generator("cuda").manual_seed(seed))
    x = pipe._pack_latents(noise, 1, 16, height // 8, width // 8)
    for k in range(steps):
        v = native_velocity(pipe, x, fused, full_mask, rotary, sig[k])
        x = x + (sig[k+1] - sig[k]) * v
    return decode_image_latents(pipe, x, (hp, wp)), x


def invert(pipe, x0, fused, mask, rotary, sig, mode="euler", fp_time="low"):
    x = x0.clone()
    n = len(sig) - 1
    for k in range(n - 1, -1, -1):
        lo, hi = sig[k+1], sig[k]
        dt = hi - lo
        if mode == "euler":
            v = native_velocity(pipe, x, fused, mask, rotary, lo)
            x = x + dt * v
        else:
            x_est = x.clone()
            t_iter = lo if fp_time == "low" else hi
            for _ in range(2 if mode == "fp2" else 3):
                v = native_velocity(pipe, x_est, fused, mask, rotary, t_iter)
                x_est = x + dt * v
            x = x_est
    return x


def denoise(pipe, x, fused, mask, rotary, sig):
    for k in range(len(sig)-1):
        v = native_velocity(pipe, x, fused, mask, rotary, sig[k])
        x = x + (sig[k+1] - sig[k]) * v
    return x


def psnr(a, b):
    aa = np.asarray(a).astype(np.float32) / 255
    bb = np.asarray(b).astype(np.float32) / 255
    return -10 * math.log10(np.mean((aa-bb)**2) + 1e-10)


def main():
    pipe = load_krea2_turbo()
    prompt = "a stone lighthouse on a rocky cliff overlooking turbulent ocean waves, realistic daylight photograph"
    for res in [512, 1024]:
        t = time.time()
        p_img = pipe(prompt, num_inference_steps=8, height=res, width=res, guidance_scale=0.0,
                     generator=torch.Generator("cuda").manual_seed(42)).images[0]
        m_img, _ = manual_generate(pipe, prompt, res, res, seed=42)
        p_img.save(f"outputs/diagnosis/valid_pipe_{res}.png")
        m_img.save(f"outputs/diagnosis/valid_manual_{res}.png")
        print(f"res={res} pipeline-vs-manual PSNR={psnr(p_img, m_img):.3f} dB, elapsed={time.time()-t:.1f}s")

    # Inversion test on pipeline image at 512
    img = Image.open("outputs/diagnosis/valid_pipe_512.png").convert("RGB")
    x0, hw = encode_image_latents(pipe, img, 512, 512)
    fused, mask = prepare_text(pipe, "")
    pos = make_position_ids(fused.shape[1], *hw)
    rotary = pipe.transformer.rotary_emb(pos)
    full_mask = torch.cat([mask, mask.new_ones((1, x0.shape[1]))], dim=1)[:, None, None, :]
    sig = krea2_sigmas(8, 1.15)
    for mode, fp_time in [("euler", "low"), ("fp2", "high"), ("fp2", "low"), ("fp3", "low")]:
        xt = invert(pipe, x0, fused, full_mask, rotary, sig, mode=mode, fp_time=fp_time)
        rec = denoise(pipe, xt, fused, full_mask, rotary, sig)
        im = decode_image_latents(pipe, rec, hw)
        im.save(f"outputs/diagnosis/valid_inv_{mode}_{fp_time}.png")
        print(f"inv {mode} fp_time={fp_time}: latent_mse={F.mse_loss(rec.float(), x0.float()).item():.6f}, PSNR={psnr(img, im):.3f}")


if __name__ == "__main__":
    main()
