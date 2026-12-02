"""Run a small StyleID++ ablation on real benchmark images."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from krea_style_id.loader import load_krea2_turbo
from krea_style_id.styleid_pp import StyleIDConfig, style_transfer

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT.parent / "outputs" / "styleid_smoke"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    pipe = load_krea2_turbo()
    content = Image.open(ROOT / "benchmark_images/content/fox.jpg").convert("RGB")
    style = Image.open(ROOT / "benchmark_images/style/starry_night.jpg").convert("RGB")
    configs = [
        ("native", StyleIDConfig(pdr=False, acr=False, height=512, width=512, show_progress=True)),
        ("pdr", StyleIDConfig(pdr=True, acr=False, height=512, width=512, show_progress=True)),
        ("pdr_acr", StyleIDConfig(pdr=True, acr=True, height=512, width=512, show_progress=True)),
    ]
    caches = {}
    results = []
    for name, cfg in configs:
        t0 = time.time()
        if "content" not in caches:
            # Build caches once with the common inversion settings.
            from krea_style_id.styleid_pp import invert_and_record, prepare_text
            fused, mask = prepare_text(pipe, cfg.prompt)
            caches["content"] = invert_and_record(pipe, content, cfg, fused, mask, record_content_queries=False)
            caches["style"] = invert_and_record(pipe, style, cfg, fused, mask)
        im, meta = style_transfer(pipe, content, style, cfg, content_cache=caches["content"], style_cache=caches["style"])
        path = OUT / f"fox_starry_{name}.png"
        im.save(path)
        results.append({"config": name, "seconds": round(time.time() - t0, 2), "path": str(path), **meta})
        print(f"{name}: {results[-1]['seconds']}s -> {path}")
    (OUT / "results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
