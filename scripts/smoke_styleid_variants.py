"""Probe practical Krea 2 StyleID++ settings after the full-injection smoke test."""
from __future__ import annotations
import json, sys, time
from pathlib import Path
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from krea_style_id.loader import load_krea2_turbo
from dataclasses import replace
from krea_style_id.styleid_pp import StyleIDConfig, style_transfer, invert_and_record, prepare_text

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT.parent / "outputs" / "styleid_variants"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    pipe = load_krea2_turbo()
    content = Image.open(ROOT / "benchmark_images/content/fox.jpg").convert("RGB")
    style = Image.open(ROOT / "benchmark_images/style/starry_night.jpg").convert("RGB")
    configs = [
        ("native_late_inv", dict(pdr=False, acr=False, inject_layers=tuple(range(20, 28)), inject_start=2)),
        ("pdr_late_inv", dict(pdr=True, acr=False, inject_layers=tuple(range(20, 28)), inject_start=2)),
        ("acr_late_inv", dict(pdr=True, acr=True, inject_layers=tuple(range(20, 28)), inject_start=2)),
        ("acr_late_fwd2", dict(pdr=True, acr=True, inject_layers=tuple(range(20, 28)), inject_start=2, trajectory="forward_noising", start_step=2)),
        ("acr_all_fwd2", dict(pdr=True, acr=True, inject_layers=tuple(range(28)), inject_start=2, trajectory="forward_noising", start_step=2)),
        ("acr_late_fwd3", dict(pdr=True, acr=True, inject_layers=tuple(range(20, 28)), inject_start=3, trajectory="forward_noising", start_step=3)),
        ("pdr_late_fwd2", dict(pdr=True, acr=False, inject_layers=tuple(range(20, 28)), inject_start=2, trajectory="forward_noising", start_step=2)),
    ]
    cache_by_traj = {}
    results = []
    for name, kwargs in configs:
        cfg = StyleIDConfig(height=512, width=512, show_progress=False, **kwargs)
        traj = cfg.trajectory
        if traj not in cache_by_traj:
            fused, mask = prepare_text(pipe, cfg.prompt)
            cache_cfg = replace(cfg, inject_layers=tuple(range(28)))
            cache_by_traj[traj] = (
                invert_and_record(pipe, content, cache_cfg, fused, mask, noise_seed=cfg.seed),
                invert_and_record(pipe, style, cache_cfg, fused, mask, noise_seed=cfg.seed + 1),
            )
        cc, sc = cache_by_traj[traj]
        t0 = time.time()
        im, meta = style_transfer(pipe, content, style, cfg, content_cache=cc, style_cache=sc)
        path = OUT / f"{name}.png"
        im.save(path)
        results.append({"name": name, "seconds": round(time.time()-t0, 2), "path": str(path), **meta})
        print(f"{name}: {results[-1]['seconds']}s")
    (OUT / "results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
