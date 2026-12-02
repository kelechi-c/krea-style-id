"""Test Krea 2's position-free RoPE channel subset for style retrieval."""
from __future__ import annotations
import sys, time
from dataclasses import replace
from pathlib import Path
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from krea_style_id.loader import load_krea2_turbo
from krea_style_id.metrics import StyleTransferMetrics
from krea_style_id.styleid_pp import StyleIDConfig, style_transfer, invert_and_record, prepare_text

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT.parent / "outputs" / "axis0"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    pipe = load_krea2_turbo()
    metrics = StyleTransferMetrics()
    content = Image.open(ROOT / "benchmark_images/content/fox.jpg").convert("RGB")
    style = Image.open(ROOT / "benchmark_images/style/starry_night.jpg").convert("RGB")
    base = StyleIDConfig(height=512, width=512, trajectory="forward_noising", start_step=4,
                         inject_layers=tuple(range(28)), show_progress=False)
    fused, mask = prepare_text(pipe, "")
    cc = invert_and_record(pipe, content, base, fused, mask, noise_seed=0)
    sc = invert_and_record(pipe, style, base, fused, mask, noise_seed=1)
    ec, es = metrics.clip_embedding(content), metrics.clip_embedding(style)
    for dims in [0, 16, 32, 48, 64, 96, 128]:
        cfg = replace(base, inject_layers=tuple(range(24, 28)), inject_start=4,
                      pdr=True, acr=True, position_free_dims=dims)
        t0 = time.time()
        im, _ = style_transfer(pipe, content, style, cfg, content_cache=cc, style_cache=sc)
        im.save(OUT / f"dims_{dims}.png")
        m = metrics.evaluate(im, content, style, clip_content=ec, clip_style=es)
        print(f"dims={dims:3d}: LPIPS={m.lpips_content:.3f} CLIPc={m.clip_content:.3f} CLIPs={m.clip_style:.3f} color={m.color_wdist_style:.3f} time={time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
