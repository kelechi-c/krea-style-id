"""Tune Krea 2 StyleID++ operating points with quantitative content/style metrics."""
from __future__ import annotations
import json, sys, time
from dataclasses import replace
from pathlib import Path
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from krea_style_id.loader import load_krea2_turbo
from krea_style_id.metrics import StyleTransferMetrics
from krea_style_id.styleid_pp import StyleIDConfig, style_transfer, invert_and_record, prepare_text

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT.parent / "outputs" / "tuning"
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
    cc_q = invert_and_record(pipe, content, base, fused, mask, record_content_queries=True, noise_seed=0)
    e_content = metrics.clip_embedding(content)
    e_style = metrics.clip_embedding(style)

    configs = [
        ("base_s4", dict(start_step=4, inject_start=4)),
        ("start2_lateinject", dict(start_step=2, inject_start=4)),
        ("start3_lateinject", dict(start_step=3, inject_start=4)),
        ("start3_allinject", dict(start_step=3, inject_start=3)),
        ("start2_w05", dict(start_step=2, inject_start=2, style_strength=0.5)),
        ("temp2", dict(start_step=4, inject_start=4, attn_temp=2.0)),
        ("temp05", dict(start_step=4, inject_start=4, attn_temp=0.5)),
        ("adain05", dict(start_step=4, inject_start=4, init_adain=0.5)),
        ("text_style", dict(start_step=4, inject_start=4, text_to_style=True)),
        ("query_preserve05", dict(start_step=4, inject_start=4, query_preservation=0.5)),
        ("affinity05", dict(start_step=4, inject_start=4, lambda_aff=0.5)),
        ("kappa128", dict(start_step=4, inject_start=4, kappa_q=128, kappa_s=128)),
        ("no_acr", dict(start_step=4, inject_start=4, acr=False)),
        ("native_rope", dict(start_step=4, inject_start=4, pdr=False, acr=False)),
    ]
    results = []
    for name, kwargs in configs:
        cfg = replace(base, inject_layers=tuple(range(24, 28)), **kwargs)
        use_cc = cc_q if cfg.query_preservation > 0 else cc
        t0 = time.time()
        im, meta = style_transfer(pipe, content, style, cfg, content_cache=use_cc, style_cache=sc)
        path = OUT / f"{name}.png"
        im.save(path)
        m = metrics.evaluate(im, content, style, clip_content=e_content, clip_style=e_style)
        row = {
            "name": name, "seconds": round(time.time()-t0, 2), "path": str(path),
            "lpips_content": m.lpips_content, "psnr_content": m.psnr_content,
            "clip_content": m.clip_content, "clip_style": m.clip_style,
            "color_wdist_style": m.color_wdist_style,
            "attn_temp": cfg.attn_temp, "style_strength": cfg.style_strength,
            "start_step": cfg.start_step, "inject_start": cfg.inject_start,
            "pdr": cfg.pdr, "acr": cfg.acr,
        }
        results.append(row)
        print(f"{name:20s} LPIPS={m.lpips_content:.3f} CLIPc={m.clip_content:.3f} CLIPs={m.clip_style:.3f} color={m.color_wdist_style:.3f}")
    (OUT / "tuning_results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
