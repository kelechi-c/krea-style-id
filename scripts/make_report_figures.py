"""Render the Krea 2 surgical-diagnosis and StyleID++ report figures."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import qualia
from qualia import colors

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT.parent
DIAG = WORK / "outputs" / "diagnosis"
BENCH = WORK / "outputs" / "benchmark"
OUT = WORK / "outputs" / "report_figures"
OUT.mkdir(parents=True, exist_ok=True)

BLUE = colors.theme_blue
ORANGE = colors.theme_orange
RED = colors.theme_red
GREEN = colors.theme_green
PURPLE = colors.theme_purple
GRAY = colors.theme_gray


def save_fig(fig, stem: str):
    qualia.style(fig)
    qualia.save_figure(fig, str(OUT / f"{stem}.svg"))
    fig.savefig(OUT / f"{stem}.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {stem}")


def font(size=20):
    for path in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def labeled_grid(items, path, cell=256, label_h=34, cols=None):
    """items: [(label, PIL image or path)]."""
    imgs = [(label, Image.open(p).convert("RGB") if isinstance(p, (str, Path)) else p.convert("RGB")) for label, p in items]
    cols = cols or len(imgs)
    rows = int(np.ceil(len(imgs) / cols))
    canvas = Image.new("RGB", (cols * cell, rows * (cell + label_h)), "white")
    draw = ImageDraw.Draw(canvas)
    f = font(max(13, cell // 15))
    for i, (label, im) in enumerate(imgs):
        x, y = (i % cols) * cell, (i // cols) * (cell + label_h)
        im = im.resize((cell, cell), Image.Resampling.LANCZOS)
        canvas.paste(im, (x, y + label_h))
        draw.text((x + 6, y + 7), label, fill="black", font=f)
    canvas.save(path)
    print(f"saved {path}")


def plot_layer_anatomy(rep):
    layers = np.arange(28)
    d = rep["probe_2_3_4_dynamics"]
    leak = rep["probe_4_rope_leakage"]
    sref = rep["probe_7_sref_propagation"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    ax = axes[0, 0]
    ax.plot(layers, leak["corr_native_by_layer"], color=RED, marker="o", ms=3, label="Native RoPE")
    ax.plot(layers, leak["corr_pdr_by_layer"], color=BLUE, marker="o", ms=3, label="PDR")
    ax.set(xlabel="Transformer block", ylabel="Coordinate–centroid Corr ↓", title="Cross-image positional leakage")
    ax.legend(frameon=False)
    ax.set_ylim(bottom=0)

    ax = axes[0, 1]
    ax.plot(layers, d["mean_img2txt_mass_by_layer"], color=PURPLE, label="Prompt tokens")
    ax.plot(layers, sref["mass_sref_by_layer"], color=ORANGE, label="108 style tokens")
    ax.set(xlabel="Transformer block", ylabel="Image-query attention mass", title="Text and global-style conditioning")
    ax.legend(frameon=False)
    ax.set_ylim(bottom=0)

    ax = axes[1, 0]
    ax.plot(layers, d["mean_sig_gate_img_by_layer"], color=BLUE, label="Mean sigmoid gate")
    ax.plot(layers, d["mean_sig_gate_closed_by_layer"], color=RED, label="Fraction below 0.1")
    ax.set(xlabel="Transformer block", ylabel="Fraction / mean", title="Sigmoid output-gate selectivity")
    ax.legend(frameon=False)
    ax.set_ylim(0, 1)

    ax = axes[1, 1]
    ax.plot(layers, d["mean_entropy_by_layer"], color=GREEN)
    ax.set(xlabel="Transformer block", ylabel="Normalized image attention entropy", title="Spatial attention concentration")
    ax.set_ylim(0, 1)
    save_fig(fig, "layer_anatomy")


def plot_modulation(rep):
    arrays = np.load(DIAG / "krea2_arrays.npz")
    fields = [
        ("pregate_rms", "Attention pre-gate RMS"),
        ("postgate_rms", "MLP post-gate RMS"),
        ("attn_delta_img", "Attention residual / residual-stream norm"),
        ("ff_delta_img", "MLP residual / residual-stream norm"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5), constrained_layout=True)
    for ax, (key, title) in zip(axes.ravel(), fields):
        im = ax.imshow(arrays[key], aspect="auto", origin="lower", cmap="viridis")
        ax.set(xlabel="Transformer block", ylabel="Denoising step", title=title)
        fig.colorbar(im, ax=ax, shrink=0.85)
    save_fig(fig, "modulation_dynamics")


def plot_rope_textfusion(rep):
    d = rep["probe_2_3_4_dynamics"]
    taps = rep["probe_1_anatomy"]["text_fusion_tap_weights"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    ax = axes[0]
    x = np.arange(3)
    width = 0.36
    ax.bar(x - width / 2, d["mean_rope_q_axis_share"], width, label="Queries", color=BLUE)
    ax.bar(x + width / 2, d["mean_rope_k_axis_share"], width, label="Keys", color=ORANGE)
    ax.set_xticks(x, ["Axis 0\n32 channels\n(position 0)", "Axis 1\n48 channels\nheight", "Axis 2\n48 channels\nwidth"])
    ax.set(ylabel="Mean squared-energy share", title="RoPE channel energy")
    ax.legend(frameon=False)
    ax.set_ylim(0, 0.55)

    ax = axes[1]
    vals = [t["weight"] for t in taps]
    labels = [str(t["qwen_layer"]) for t in taps]
    bar_colors = [RED if v < 0 else BLUE for v in vals]
    ax.bar(labels, vals, color=bar_colors)
    ax.axhline(0, color="black", lw=0.7)
    ax.set(xlabel="Tapped Qwen3-VL decoder layer", ylabel="Text-fusion projector weight", title="Learned Qwen3-VL layer taps")
    save_fig(fig, "rope_and_text_fusion")


def plot_inversion(rep):
    rows = rep["probe_5_inversion"]
    rows = sorted(rows, key=lambda r: r["psnr"])
    names = [r["method"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), constrained_layout=True)
    axes[0].barh(names, [r["psnr"] for r in rows], color=BLUE)
    axes[0].set(xlabel="Reconstruction PSNR (dB) ↑", title="Flow inversion / noising reconstruction")
    axes[1].barh(names, [r["lpips"] for r in rows], color=ORANGE)
    axes[1].set(xlabel="Reconstruction LPIPS ↓", title="Perceptual reconstruction error")
    save_fig(fig, "inversion_forensics")


def plot_causal(rep):
    rows = rep["probe_6_causal_windows"]
    names = [r["window"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    axes[0].bar(names, [r["clip_style_sim"] for r in rows], color=ORANGE)
    axes[0].set(xlabel="Injected four-block window", ylabel="CLIP similarity to style ↑", title="Style strength by injection window")
    axes[0].tick_params(axis="x", rotation=45)
    axes[1].bar(names, [r["lpips_content"] for r in rows], color=BLUE)
    axes[1].set(xlabel="Injected four-block window", ylabel="LPIPS to content ↓", title="Content preservation by injection window")
    axes[1].tick_params(axis="x", rotation=45)
    save_fig(fig, "causal_layer_windows")


def plot_benchmark():
    rows = json.loads((BENCH / "benchmark_results.json").read_text())
    orig = [r for r in rows if r["variant"] == "orig"]
    methods = list(dict.fromkeys(r["method"] for r in orig))
    means = []
    for m in methods:
        rs = [r for r in orig if r["method"] == m]
        means.append({
            "method": m,
            "clip_content": float(np.mean([r["clip_content"] for r in rs])),
            "clip_style": float(np.mean([r["clip_style"] for r in rs])),
            "lpips_content": float(np.mean([r["lpips_content"] for r in rs])),
            "swap_lpips": float(np.mean([r["swap_lpips"] for r in rs])),
        })
    fig, (ax, ax_key) = plt.subplots(
        1, 2, figsize=(12, 6), gridspec_kw={"width_ratios": [1.65, 1.0]}, constrained_layout=True
    )
    ordered = sorted(means, key=lambda r: r["clip_content"] + r["clip_style"], reverse=True)
    for i, r in enumerate(ordered, start=1):
        ax.scatter(r["clip_content"], r["clip_style"], s=70 + 500 * r["swap_lpips"], alpha=0.82, color=BLUE)
        dx, dy = [(5, 5), (5, -13), (-14, 5), (-14, -13)][(i - 1) % 4]
        ax.annotate(str(i), (r["clip_content"], r["clip_style"]), xytext=(dx, dy), textcoords="offset points",
                    fontsize=9, weight="bold", bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.8))
    ax.set(xlabel="Mean CLIP similarity to content ↑", ylabel="Mean CLIP similarity to style ↑",
           title="Content–style trade-off (marker area ∝ style-swap LPIPS)")
    ax_key.axis("off")
    ax_key.set_title("Method key (mean swap LPIPS)", loc="left")
    for i, r in enumerate(ordered, start=1):
        ax_key.text(0.0, 0.96 - (i - 1) * 0.085, f"{i:2d}  {r['method']}\n     swap LPIPS {r['swap_lpips']:.3f}",
                    transform=ax_key.transAxes, va="top", fontsize=10)
    save_fig(fig, "benchmark_tradeoff")

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), constrained_layout=True)
    for ax, key, title in zip(axes, ["lpips_content", "clip_style", "swap_lpips"],
                              ["Content LPIPS ↓", "Style CLIP ↑", "Style-swap LPIPS ↓"]):
        vals = [r[key] for r in means]
        ax.barh(methods, vals, color=BLUE if key != "clip_style" else ORANGE)
        ax.set(xlabel=title)
        ax.invert_yaxis()
    save_fig(fig, "benchmark_method_means")


def make_grids(rep):
    pair = "fox__starry_night"
    methods = [
        ("native_full", "Native full"),
        ("styleidpp_full", "StyleID++ full"),
        ("native_late", "Native late"),
        ("styleidpp_late", "StyleID++ late"),
        ("styleidpp_late_qp", "Late + query pres."),
        ("styleidpp_axis64", "Position-free 64"),
        ("global_tokens", "Global tokens"),
        ("hybrid_global_local", "Hybrid global + local"),
    ]
    items = [
        ("Content", ROOT / "benchmark_images/content/fox.jpg"),
        ("Style", ROOT / "benchmark_images/style/starry_night.jpg"),
    ] + [(label, BENCH / f"{pair}__{method}__orig.png") for method, label in methods]
    labeled_grid(items, OUT / "method_grid.png", cell=256, cols=5)

    swap_methods = ["native_full", "styleidpp_full", "styleidpp_late", "styleidpp_axis64", "global_tokens", "hybrid_global_local"]
    items = []
    for method in swap_methods:
        items.append((f"{method} · original", BENCH / f"{pair}__{method}__orig.png"))
        items.append((f"{method} · swapped", BENCH / f"{pair}__{method}__swap.png"))
    labeled_grid(items, OUT / "style_swap_grid.png", cell=256, cols=4)

    items = [("Content", DIAG / "diag_sample_512.png"), ("Style", DIAG / "diag_style_512.png")]
    for lo, hi in [(0, 4), (4, 8), (8, 12), (12, 16), (16, 20), (20, 24), (24, 28), (0, 28)]:
        items.append((f"Blocks {lo}–{hi-1}", DIAG / f"causal_win_{lo}_{hi}.png"))
    labeled_grid(items, OUT / "causal_window_grid.png", cell=256, cols=5)


def main():
    rep = json.loads((DIAG / "krea2_diagnosis.json").read_text())
    plot_layer_anatomy(rep)
    plot_modulation(rep)
    plot_rope_textfusion(rep)
    plot_inversion(rep)
    plot_causal(rep)
    plot_benchmark()
    make_grids(rep)


if __name__ == "__main__":
    main()
