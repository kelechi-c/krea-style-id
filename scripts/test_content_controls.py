"""Control: verify content VAE roundtrip and no-injection denoising before style injection."""
from __future__ import annotations
import sys
from pathlib import Path
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from krea_style_id.loader import load_krea2_turbo, encode_image_latents, decode_image_latents
from krea_style_id.styleid_pp import StyleIDConfig, invert_and_record, prepare_text, style_transfer

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT.parent / "outputs" / "controls"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    pipe = load_krea2_turbo()
    content = Image.open(ROOT / "benchmark_images/content/fox.jpg").convert("RGB")
    style = Image.open(ROOT / "benchmark_images/style/starry_night.jpg").convert("RGB")
    x0, hw = encode_image_latents(pipe, content, 512, 512)
    decode_image_latents(pipe, x0, hw).save(OUT / "fox_vae.png")
    for traj in ["forward_noising", "inversion"]:
        cfg = StyleIDConfig(height=512, width=512, trajectory=traj, start_step=2,
                            inject_layers=(), show_progress=False)
        fused, mask = prepare_text(pipe, "")
        cc = invert_and_record(pipe, content, cfg, fused, mask, noise_seed=0)
        sc = invert_and_record(pipe, style, cfg, fused, mask, noise_seed=1)
        im, _ = style_transfer(pipe, content, style, cfg, content_cache=cc, style_cache=sc)
        im.save(OUT / f"fox_noinject_{traj}.png")
        print("saved", traj)


if __name__ == "__main__":
    main()
