"""Benchmark StyleID, StyleID++, and Krea-specific style-control variants.

Every method is evaluated on the same real content/style pairs at 512x512.
The style reference is also top/bottom swapped for an output-level positional
leakage measurement (LPIPS between original- and swapped-reference outputs).
"""
from __future__ import annotations

import asyncio
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from krea_style_id.loader import load_krea2_turbo
from krea_style_id.metrics import StyleTransferMetrics, top_bottom_swap
from krea_style_id.sref import SrefAdapter
from krea_style_id.styleid_pp import StyleIDConfig, style_transfer, invert_and_record, prepare_text

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT.parent / "outputs" / "benchmark"
OUT.mkdir(parents=True, exist_ok=True)

PAIRS = [
    ("fox", "starry_night", "a red fox standing in fresh snow"),
    ("portrait", "the_kiss", "a portrait of a person"),
    ("mountains", "great_wave", "a dramatic mountain landscape"),
    ("city", "mondrian", "a dense cityscape with tall buildings"),
]


def method_specs():
    full = dict(trajectory="inversion", inversion="fp3", start_step=0,
                inject_layers=tuple(range(28)), inject_start=0)
    late = dict(trajectory="forward_noising", start_step=4,
                inject_layers=tuple(range(24, 28)), inject_start=4)
    return [
        ("native_full", full | dict(pdr=False, acr=False)),
        ("pdr_full", full | dict(pdr=True, acr=False)),
        ("styleidpp_full", full | dict(pdr=True, acr=True)),
        ("native_late", late | dict(pdr=False, acr=False)),
        ("pdr_late", late | dict(pdr=True, acr=False)),
        ("styleidpp_late", late | dict(pdr=True, acr=True)),
        ("styleidpp_late_qp", late | dict(pdr=True, acr=True, query_preservation=0.5)),
        ("styleidpp_axis64", late | dict(pdr=True, acr=True, position_free_dims=64)),
        ("global_tokens", late | dict(inject_layers=(), pdr=True, acr=True)),
        ("hybrid_global_local", late | dict(pdr=True, acr=True)),
        ("hybrid_global_local_soft", late | dict(pdr=True, acr=True, style_strength=0.5)),
    ]


async def write_table(rows):
    import qualia
    table = qualia.table("krea2-styleid-benchmark", replace_own=True)
    receipt = await table.write(rows, row_ids=[f"{r['pair']}:{r['method']}:{r['variant']}" for r in rows])
    print("benchmark table:", receipt)


def main():
    pipe = load_krea2_turbo()
    metrics = StyleTransferMetrics()
    adapter = SrefAdapter.from_pretrained()
    specs = method_specs()
    all_rows = []

    for content_name, style_name, prompt in PAIRS:
        pair = f"{content_name}__{style_name}"
        content = Image.open(ROOT / f"benchmark_images/content/{content_name}.jpg").convert("RGB")
        style = Image.open(ROOT / f"benchmark_images/style/{style_name}.jpg").convert("RGB")
        swapped = top_bottom_swap(style)
        ec, es = metrics.clip_embedding(content), metrics.clip_embedding(style)

        base = StyleIDConfig(height=512, width=512, prompt=prompt, inversion_prompt="",
                             inject_layers=tuple(range(28)), show_progress=False)
        fused, mask = prepare_text(pipe, "")
        caches = {}
        for traj in ["inversion", "forward_noising"]:
            cfg = replace(base, trajectory=traj)
            caches[(traj, False)] = (
                invert_and_record(pipe, content, cfg, fused, mask, record_content_queries=True, noise_seed=0),
                invert_and_record(pipe, style, cfg, fused, mask, noise_seed=1),
            )
            caches[(traj, True)] = (
                caches[(traj, False)][0],
                invert_and_record(pipe, swapped, cfg, fused, mask, noise_seed=1),
            )
        token_blocks = {
            False: adapter.block_from_image(pipe, style, strength=6.0),
            True: adapter.block_from_image(pipe, swapped, strength=6.0),
        }

        for method, kwargs in specs:
            cfg = replace(base, **kwargs)
            is_global = method == "global_tokens"
            use_tokens = method.startswith("global") or method.startswith("hybrid")
            for is_swap in [False, True]:
                cc, sc = caches[(cfg.trajectory, is_swap)]
                tok = token_blocks[is_swap] if use_tokens else None
                t0 = time.time()
                im, meta = style_transfer(pipe, content, style if not is_swap else swapped, cfg,
                                          content_cache=cc, style_cache=sc, style_token_block=tok)
                suffix = "swap" if is_swap else "orig"
                path = OUT / f"{pair}__{method}__{suffix}.png"
                im.save(path)
                m = metrics.evaluate(im, content, style, clip_content=ec, clip_style=es)
                row = {
                    "pair": pair, "content": content_name, "style": style_name,
                    "method": method, "variant": suffix,
                    "trajectory": cfg.trajectory, "start_step": cfg.start_step,
                    "inject_start": cfg.inject_start, "layers": f"{min(cfg.inject_layers) if cfg.inject_layers else -1}-{max(cfg.inject_layers) if cfg.inject_layers else -1}",
                    "pdr": cfg.pdr, "acr": cfg.acr, "position_free_dims": cfg.position_free_dims,
                    "query_preservation": cfg.query_preservation, "style_strength": cfg.style_strength,
                    "global_tokens": 108 if use_tokens else 0,
                    "lpips_content": m.lpips_content, "psnr_content": m.psnr_content,
                    "clip_content": m.clip_content, "clip_style": m.clip_style,
                    "color_wdist_style": m.color_wdist_style,
                    "seconds": round(time.time() - t0, 2),
                }
                all_rows.append(row)
                print(f"{pair:24s} {method:24s} {suffix:4s} LPIPS={m.lpips_content:.3f} CLIPc={m.clip_content:.3f} CLIPs={m.clip_style:.3f}")

        # Add the output-level swap metric to both variants of each method.
        for method, _ in specs:
            orig = next(r for r in all_rows if r["pair"] == pair and r["method"] == method and r["variant"] == "orig")
            swap = next(r for r in all_rows if r["pair"] == pair and r["method"] == method and r["variant"] == "swap")
            im_o = Image.open(OUT / f"{pair}__{method}__orig.png")
            im_s = Image.open(OUT / f"{pair}__{method}__swap.png")
            swap_lp = metrics.lpips(im_o, im_s)
            orig["swap_lpips"] = swap_lp
            swap["swap_lpips"] = swap_lp
            print(f"  {method:24s} swap_LPIPS={swap_lp:.4f}")

    (OUT / "benchmark_results.json").write_text(json.dumps(all_rows, indent=2))
    asyncio.run(write_table(all_rows))
    print(f"Saved {len(all_rows)} benchmark rows to {OUT}")


if __name__ == "__main__":
    main()
