"""Find a content-preserving Krea 2 style-transfer operating point."""
from __future__ import annotations
import sys, time
from pathlib import Path
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from krea_style_id.loader import load_krea2_turbo
from krea_style_id.styleid_pp import StyleIDConfig, style_transfer, invert_and_record, prepare_text

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT.parent / "outputs" / "start_strength"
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
    for start in [3, 4, 5, 6]:
        configs.append((f"control_s{start}", dict(start_step=start, inject_layers=(), inject_start=start)))
    for start in [3, 4, 5]:
        for strength in [1.0, 0.5, 0.25]:
            configs.append((f"acr_s{start}_w{strength}", dict(start_step=start, inject_start=start,
                             inject_layers=tuple(range(20, 28)), pdr=True, acr=True, style_strength=strength)))
    for name, kwargs in configs:
        cfg = StyleIDConfig(height=512, width=512, trajectory="forward_noising", show_progress=False, **kwargs)
        t0 = time.time()
        im, _ = style_transfer(pipe, content, style, cfg, content_cache=cc, style_cache=sc)
        im.save(OUT / f"{name}.png")
        print(name, round(time.time()-t0, 2))


if __name__ == "__main__":
    main()
