"""Evaluate Chameleon/Lyra global style tokens alone and with local StyleID++ retrieval."""
from __future__ import annotations
import sys, time
from dataclasses import replace
from pathlib import Path
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from krea_style_id.loader import load_krea2_turbo
from krea_style_id.metrics import StyleTransferMetrics
from krea_style_id.sref import SrefAdapter
from krea_style_id.styleid_pp import StyleIDConfig, style_transfer, invert_and_record, prepare_text

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT.parent / "outputs" / "hybrid"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    pipe = load_krea2_turbo()
    adapter = SrefAdapter.from_pretrained()
    metrics = StyleTransferMetrics()
    content = Image.open(ROOT / "benchmark_images/content/fox.jpg").convert("RGB")
    style = Image.open(ROOT / "benchmark_images/style/starry_night.jpg").convert("RGB")
    block = adapter.block_from_image(pipe, style, strength=6.0)
    print("style block:", block.shape, block.dtype, "norm", block.float().norm().item())
    base = StyleIDConfig(height=512, width=512, trajectory="forward_noising", start_step=4,
                         prompt="a red fox standing in fresh snow", inversion_prompt="",
                         inject_layers=tuple(range(28)), show_progress=False)
    fused, mask = prepare_text(pipe, base.inversion_prompt)
    cc = invert_and_record(pipe, content, base, fused, mask, noise_seed=0)
    sc = invert_and_record(pipe, style, base, fused, mask, noise_seed=1)
    ec, es = metrics.clip_embedding(content), metrics.clip_embedding(style)
    configs = [
        ("local_only", None, dict(inject_layers=tuple(range(24, 28)), inject_start=4, pdr=True, acr=True)),
        ("global_s3", block * 0.5, dict(inject_layers=(), inject_start=4)),
        ("global_s6", block, dict(inject_layers=(), inject_start=4)),
        ("global_s9", block * 1.5, dict(inject_layers=(), inject_start=4)),
        ("hybrid_s3_local", block * 0.5, dict(inject_layers=tuple(range(24, 28)), inject_start=4, pdr=True, acr=True)),
        ("hybrid_s6_local", block, dict(inject_layers=tuple(range(24, 28)), inject_start=4, pdr=True, acr=True)),
        ("hybrid_s6_local_w05", block, dict(inject_layers=tuple(range(24, 28)), inject_start=4, pdr=True, acr=True, style_strength=0.5)),
        ("hybrid_s6_axis64", block, dict(inject_layers=tuple(range(24, 28)), inject_start=4, pdr=True, acr=True, position_free_dims=64)),
    ]
    for name, tok, kwargs in configs:
        cfg = replace(base, **kwargs)
        t0 = time.time()
        im, _ = style_transfer(pipe, content, style, cfg, content_cache=cc, style_cache=sc, style_token_block=tok)
        im.save(OUT / f"{name}.png")
        m = metrics.evaluate(im, content, style, clip_content=ec, clip_style=es)
        print(f"{name:22s} LPIPS={m.lpips_content:.3f} CLIPc={m.clip_content:.3f} CLIPs={m.clip_style:.3f} color={m.color_wdist_style:.3f} time={time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
