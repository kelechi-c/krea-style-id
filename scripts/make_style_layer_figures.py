"""Generate figures for the Krea 2 Turbo DiT style-layer detection study."""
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
IN_DIR = WORK / "outputs" / "style_layers"
OUT_DIR = IN_DIR / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

STYLE_C = colors.theme_orange
CONTENT_C = colors.theme_blue
GRAM_C = colors.theme_purple
CAUSAL_C = colors.theme_red
COLOR_C = colors.theme_green
GRAY_C = colors.theme_gray


def save_fig(fig, stem: str):
    qualia.style(fig)
    qualia.save_figure(fig, str(OUT_DIR / f"{stem}.svg"))
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {stem}")


def font(size=18):
    for p in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]:
        if Path(p).exists():
            return ImageFont.truetype(path, size) if (path := p) else None
    return ImageFont.load_default()


def labeled_grid(items, path, cell=240, label_h=34, cols=6):
    imgs = [(label, Image.open(p).convert("RGB") if isinstance(p, (str, Path)) else p.convert("RGB")) for label, p in items]
    rows = int(np.ceil(len(imgs) / cols))
    canvas = Image.new("RGB", (cols * cell, rows * (cell + label_h)), "white")
    draw = ImageDraw.Draw(canvas)
    f = font(14)
    for i, (label, im) in enumerate(imgs):
        x, y = (i % cols) * cell, (i // cols) * (cell + label_h)
        im = im.resize((cell, cell), Image.Resampling.LANCZOS)
        canvas.paste(im, (x, y + label_h))
        draw.text((x + 6, y + 7), label, fill="black", font=f)
    canvas.save(path)
    print(f"saved {path}")


def main():
    probes = json.loads((IN_DIR / "probe_results.json").read_text())
    sae_cau = json.loads((IN_DIR / "sae_causal_results.json").read_text())

    p_rows = probes["layer_rows"]
    s_rows = sae_cau["sae_rows"]
    c_rows = sae_cau["causal_rows"]
    layers = np.arange(28)

    # Figure 1: Probes & TopK SAE decomposition (2x2)
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.5), constrained_layout=True)

    ax = axes[0, 0]
    ax.plot(layers, [r["dh_r2_style"] for r in p_rows], color=STYLE_C, marker="o", ms=3.5, label="Style $R^2$ ($\\Delta h_l$)")
    ax.plot(layers, [r["dh_r2_content"] for r in p_rows], color=CONTENT_C, marker="s", ms=3.5, label="Content $R^2$ ($\\Delta h_l$)")
    ax.plot(layers, [r["h_r2_style"] for r in p_rows], color=STYLE_C, ls="--", alpha=0.65, label="Style $R^2$ (cumulative $h_l$)")
    ax.set(xlabel="Transformer block", ylabel="ANOVA variance fraction ($R^2$)", title="Visual variance decomposition (prompt-free)")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=8.5)

    ax = axes[0, 1]
    ax.plot(layers, [r["dh_probe_style_acc"] for r in p_rows], color=STYLE_C, marker="o", ms=3.5, label="Style probe ($\\Delta h_l$ mean)")
    ax.plot(layers, [r["gram_dh_probe_style_acc"] for r in p_rows], color=GRAM_C, marker="^", ms=3.5, label="Style probe (Gram $\\Delta h_l$)")
    ax.plot(layers, [r["dh_probe_content_acc"] for r in p_rows], color=CONTENT_C, marker="s", ms=3.5, label="Content probe ($\\Delta h_l$ mean)")
    ax.axhline(1.0 / 6.0, color=GRAY_C, ls=":", lw=1.2, label="Chance (16.7%)")
    ax.set(xlabel="Transformer block", ylabel="Leave-one-group-out accuracy", title="Cross-validated linear probes")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=8.5)

    ax = axes[1, 0]
    ax.plot(layers, [r["dh_sae_var_share_style"] for r in s_rows], color=STYLE_C, marker="o", ms=3.5, label="SAE style variance share")
    ax.plot(layers, [r["dh_sae_var_share_content"] for r in s_rows], color=CONTENT_C, marker="s", ms=3.5, label="SAE content variance share")
    ax.plot(layers, [r["dh_sae_ood_sae_art_auc"] for r in s_rows], color=GRAM_C, ls="--", label="OOD real art vs photo AUC")
    ax.set(xlabel="Transformer block", ylabel="Share / OOD AUC", title="TopK SAE ($M=8,192, k=32$) on $\\Delta h_l$")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=8.5)

    ax = axes[1, 1]
    w = 0.42
    ax.bar(layers - w / 2, [r["dh_sae_n_style_mono"] for r in s_rows], width=w, color=STYLE_C, label="Monosemantic style latents")
    ax.bar(layers + w / 2, [r["dh_sae_n_content_mono"] for r in s_rows], width=w, color=CONTENT_C, label="Monosemantic content latents")
    ax.set(xlabel="Transformer block", ylabel="Active latent count", title="SAE monosemantic style vs content features")
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, fontsize=8.5)

    save_fig(fig, "style_layers_probes_and_sae")

    # Figure 2: Causal layer sweeps + Attn/MLP + Trajectory heatmap (2x2)
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.5), constrained_layout=True)

    ax = axes[0, 0]
    ax.plot(layers, [r["patch_style_gain"] for r in c_rows], color=CAUSAL_C, marker="o", ms=3.5, label="Normalized style CLIP gain")
    ax.plot(layers, [r["patch_lpips_content"] for r in c_rows], color=CONTENT_C, marker="s", ms=3.5, label="Content LPIPS shift")
    ax.axhline(0.0, color=GRAY_C, lw=0.8)
    ax.set(xlabel="Patched block", ylabel="Score / shift", title="Causal Sweep A: single-block residual patching")
    ax.legend(frameon=False, fontsize=8.5)

    ax = axes[0, 1]
    ax.plot(layers, [r["kv_clip_style_delta"] for r in c_rows], color=STYLE_C, marker="o", ms=3.5, label="$\\Delta$ Style CLIP vs uninjected")
    ax.plot(layers, [r["kv_color_gain"] for r in c_rows], color=COLOR_C, marker="^", ms=3.5, label="Palette Wasserstein gain")
    ax.plot(layers, [r["kv_lpips_content"] for r in c_rows], color=CONTENT_C, ls="--", label="Content LPIPS")
    ax.axhline(0.0, color=GRAY_C, lw=0.8)
    ax.set(xlabel="Injected block", ylabel="Delta / LPIPS", title="Causal Sweep B: single-block PDR+ACR K/V injection")
    ax.legend(frameon=False, fontsize=8.5)

    ax = axes[1, 0]
    ax.plot(layers, [r["attn_r2_style"] for r in p_rows], color=CAUSAL_C, marker="o", ms=3.5, label="Attention write $R^2_{\\mathrm{style}}$")
    ax.plot(layers, [r["mlp_r2_style"] for r in p_rows], color=GRAM_C, marker="s", ms=3.5, label="SwiGLU MLP write $R^2_{\\mathrm{style}}$")
    ax.plot(layers, [r["v_r2_style"] for r in p_rows], color=STYLE_C, ls="--", label="Value $V$ $R^2_{\\mathrm{style}}$")
    ax.set(xlabel="Transformer block", ylabel="Style $R^2$", title="Sub-block origin of style variance")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=8.5)

    ax = axes[1, 1]
    mat = np.zeros((8, 28), dtype=np.float32)
    for r in probes["traj_grid"]:
        mat[r["step"], r["layer"]] = r["traj_dh_style_dom"]
    im = ax.imshow(mat, aspect="auto", origin="lower", cmap="RdBu_r", vmin=0.2, vmax=0.9)
    ax.set(xlabel="Transformer block", ylabel="Denoising step (0=$\\sigma$ 1.0, 7=$\\sigma$ 0.31)", title="Prompted generation style dominance $\\frac{R^2_S}{R^2_S+R^2_C}$")
    fig.colorbar(im, ax=ax, shrink=0.88)

    save_fig(fig, "style_layers_causal_map")

    # Figure 3: GQA KV-group specialization + SAE Steering Validation (1x2)
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.6), constrained_layout=True)

    ax = axes[0]
    gqa = np.zeros((12, 28), dtype=np.float32)
    for r in probes["gqa_rows"]:
        gqa[r["kv_group"], r["layer"]] = r["v_style_dom"]
    im = ax.imshow(gqa, aspect="auto", origin="lower", cmap="RdBu_r", vmin=0.25, vmax=0.85)
    ax.set(xlabel="Transformer block", ylabel="GQA KV group (0–11)", title="Style dominance across 12 KV groups ($V$)")
    fig.colorbar(im, ax=ax, shrink=0.88)

    ax = axes[1]
    steer = sae_cau.get("sae_steering_v2", sae_cau["sae_steering"])
    label_map = {
        "base_no_steer": "Base",
        "full_delta_24_27": "Full $\\Delta h$",
        "sae_all_24_27": "SAE\nall",
        "sae_style_gt_c_24_27": "SAE\n$R^2_S>R^2_C$",
        "sae_content_gt_s_24_27": "SAE\n$R^2_C\\geq R^2_S$",
        "sae_style_mono_24_27": "SAE\nmono",
        "sae_random_matched_24_27": "SAE\nrand",
    }
    modes = [label_map.get(r["mode"], r["mode"]) for r in steer]
    x = np.arange(len(steer))
    w = 0.25
    ax.bar(x - w, [r["clip_style"] for r in steer], width=w, color=STYLE_C, label="CLIP style ↑")
    ax.bar(x, [r["clip_content"] for r in steer], width=w, color=CONTENT_C, label="CLIP content ↑")
    ax.bar(x + w, [r["lpips_content"] for r in steer], width=w, color=CAUSAL_C, label="Content LPIPS ↓")
    ax.set_xticks(x, modes, fontsize=8.5)
    ax.set(ylabel="Metric value", title="Causal SAE double dissociation (blocks 24–27)")
    ax.set_ylim(0, 1.16)
    ax.legend(frameon=False, fontsize=8.5, ncol=3, loc="upper center")

    save_fig(fig, "style_layers_gqa_and_sae_steering")

    # Figure 4: Visual grid of causal single-layer patching & SAE steering on fox_impasto
    cdir = IN_DIR / "causal_samples"
    items = [
        ("Content base", cdir / "patch_fox_impasto_base.png"),
        ("Style target", cdir / "patch_fox_impasto_target.png"),
        ("SAE all 24-27", cdir / "steer2_sae_all_24_27.png"),
        ("SAE R2s>R2c 24-27", cdir / "steer2_sae_style_gt_c_24_27.png"),
        ("SAE R2c>=R2s 24-27", cdir / "steer2_sae_content_gt_s_24_27.png"),
    ]
    for l_idx in [0, 1, 5, 10, 15, 22, 24, 25, 26, 27]:
        items.append((f"Patch L{l_idx:02d}", cdir / f"patch_fox_impasto_L{l_idx:02d}.png"))
    labeled_grid(items, OUT_DIR / "style_layers_causal_grid.png", cell=220, label_h=30, cols=5)


if __name__ == "__main__":
    main()
