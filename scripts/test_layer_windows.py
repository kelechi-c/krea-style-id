"""Evaluate StyleID++ layer windows from a content-preserving noised start."""
from __future__ import annotations
import sys, time
from pathlib import Path
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from krea_style_id.loader import load_krea2_turbo
from krea_style_id.styleid_pp import StyleIDConfig, style_transfer, invert_and_record, prepare_text

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT.parent / "outputs" / "layer_windows"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    pipe = load_krea2_turbo()
    content = Image.open(ROOT / "benchmark_images/content/fox.jpg").convert("RGB")
    style = Image.open(ROOT / "benchmark_images/style/starry_night.jpg").convert("RGB")
    cfg0 = StyleIDConfig(height=512, width=512, trajectory="forward_noising", start_step=4,
                         inject_layers=tuple(range(28)), show_progress=False)
    fused, mask = prepare_text(pipe, "")
    cc = invert_and_record(pipe, content, cfg0, fused, mask, noise_seed=0)
    sc = invert_and_record(pipe, style, cfg0, fused, mask, noise_seed=1)
    configs = []
    for lo, hi in [(0,4),(4,8),(8,12),(12,16),(16,20),(20,24),(24,28),(20,28),(0,28)]:
        configs.append((f"acr_{lo}_{hi}", dict(pdr=True, acr=True, inject_layers=tuple(range(lo,hi)), style_strength=1.0)))
    configs += [
        ("native_24_28", dict(pdr=False, acr=False, inject_layers=tuple(range(24,28)), style_strength=1.0)),
        ("pdr_24_28", dict(pdr=True, acr=False, inject_layers=tuple(range(24,28)), style_strength=1.0)),
        ("acr_24_28_w075", dict(pdr=True, acr=True, inject_layers=tuple(range(24,28)), style_strength=0.75)),
        ("acr_24_28_w05", dict(pdr=True, acr=True, inject_layers=tuple(range(24,28)), style_strength=0.5)),
    ]
    for name, kwargs in configs:
        cfg = StyleIDConfig(height=512, width=512, trajectory="forward_noising", start_step=4,
                            inject_start=4, show_progress=False, **kwargs)
        t0 = time.time()
        im, _ = style_transfer(pipe, content, style, cfg, content_cache=cc, style_cache=sc)
        im.save(OUT / f"{name}.png")
        print(name, round(time.time()-t0, 2))


if __name__ == "__main__":
    main()
