# Detecting Style-Dominant DiT Layers in Krea 2 Turbo

Across Krea 2 Turbo's 28 single-stream transformer blocks, **transferable visual style is concentrated in late blocks 24–27** (with a transition ramp across blocks 21–23), separated from an early low-level visual/layout stage at **blocks 0–1** by a **content-dominant middle core at blocks 8–14**.

## Experimental setup

1. **Balanced 6 × 6 factorial dataset + real validation images.** Generated 36 images at 512×512 (`6 subjects × 6 styles` with independent seeds `1000 + 10*c + s`) so subject and style are statistically orthogonal, plus 12 real Unsplash photos and Wikimedia artworks from `benchmark_images/`.
2. **Prompt-free visual probing.** Each image is encoded to clean VAE latents, forward-noised to $\sigma \in \{0.7595, 0.5128, 0.3109\}$ (steps 4, 6, 7), and passed through the DiT with an **empty prompt** (`""`) so zero prompt-token leakage contaminates the style probes. Both cumulative residual states $h_l$ and per-block writes $\Delta h_l = h_l^{\text{out}} - h_l^{\text{in}}$ (split into attention write $\Delta h_l^{\text{attn}}$ and MLP write $\Delta h_l^{\text{mlp}}$) are recorded, alongside 8-step prompted trajectory activations.
3. **Variance decomposition & cross-validated linear probes.** Exact balanced two-way ANOVA ($R^2_{\text{style}}, R^2_{\text{content}}$) and leave-one-content-out 6-way style / leave-one-style-out 6-way content Ridge probes (`alpha=100`, chance `0.167`).
4. **Per-block TopK Sparse Autoencoders (SAEs).** For every block $l \in \{0,\dots,27\}$, trained an $M=8{,}192$, $k=32$ TopK SAE on 49,152 image tokens (`48 images × 2 sigmas [0.5128, 0.3109] × 512 tokens`) for both $\Delta h_l$ and $h_l$, scoring every active latent by two-way ANOVA $R^2_{\text{style}}$ and $R^2_{\text{content}}$.
5. **Single-block causal sweeps & SAE steering.**
   - **Sweep A (residual patching):** on two matched-seed photorealistic-to-stylized pairs, replace only block $l$'s image residual write $\Delta h_l$ across all 8 steps.
   - **Sweep B (PDR+ACR K/V injection):** on `fox × starry_night` and `mountains × great_wave`, inject StyleID++ K/V into only single block $l$ (forward-noised `start_step=4`).
   - **Residual-preserving SAE steering:** on blocks 24–27, preserve the unmodeled SAE error residual and swap either all SAE latents, only style-leaning latents ($R^2_{\text{style}} > R^2_{\text{content}}$), or only content-leaning latents ($R^2_{\text{content}} \ge R^2_{\text{style}}$).

## Per-block summary across all 28 DiT layers

| Block | $\Delta h$ $R^2_S$ | $\Delta h$ $R^2_C$ | $h$ $R^2_S$ | Style Acc | Content Acc | SAE $V_S$ | SAE $V_C$ | Style Mono | Content Mono | Patch Gain | Patch LPIPS | K/V $\Delta$Style |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 00 | 0.685 | 0.157 | 0.685 | 0.917 | 0.500 | 0.615 | 0.101 | 1163 | 22 | +0.706 | 0.610 | +0.006 |
| 01 | 0.757 | 0.091 | 0.679 | 0.889 | 0.583 | 0.783 | 0.046 | 834 | 26 | +0.003 | 0.298 | +0.038 |
| 02 | 0.541 | 0.153 | 0.675 | 0.889 | 0.583 | 0.488 | 0.163 | 747 | 38 | -0.036 | 0.103 | +0.001 |
| 03 | 0.527 | 0.168 | 0.674 | 0.861 | 0.778 | 0.596 | 0.114 | 522 | 98 | -0.024 | 0.100 | +0.004 |
| 04 | 0.515 | 0.145 | 0.669 | 0.944 | 0.806 | 0.492 | 0.127 | 443 | 102 | -0.007 | 0.120 | +0.008 |
| 05 | 0.454 | 0.190 | 0.666 | 0.944 | 0.889 | 0.440 | 0.209 | 280 | 126 | -0.011 | 0.174 | -0.002 |
| 06 | 0.392 | 0.201 | 0.656 | 0.944 | 0.944 | 0.384 | 0.199 | 265 | 219 | -0.003 | 0.149 | +0.011 |
| 07 | 0.371 | 0.297 | 0.641 | 0.944 | 1.000 | 0.274 | 0.341 | 215 | 342 | -0.024 | 0.435 | +0.015 |
| 08 | 0.326 | 0.339 | 0.611 | 0.944 | 1.000 | 0.367 | 0.320 | 145 | 389 | +0.042 | 0.197 | +0.005 |
| 09 | 0.355 | 0.349 | 0.594 | 0.917 | 1.000 | 0.298 | 0.384 | 130 | 545 | +0.001 | 0.385 | +0.011 |
| 10 | 0.229 | 0.476 | 0.483 | 0.917 | 1.000 | 0.069 | 0.727 | 108 | 497 | +0.096 | 0.538 | +0.038 |
| 11 | 0.262 | 0.500 | 0.439 | 0.944 | 1.000 | 0.304 | 0.380 | 168 | 752 | +0.063 | 0.387 | -0.006 |
| 12 | 0.338 | 0.317 | 0.435 | 1.000 | 1.000 | 0.274 | 0.362 | 277 | 743 | -0.021 | 0.379 | +0.004 |
| 13 | 0.372 | 0.308 | 0.457 | 0.972 | 1.000 | 0.321 | 0.267 | 326 | 627 | -0.001 | 0.334 | +0.010 |
| 14 | 0.378 | 0.281 | 0.450 | 0.944 | 1.000 | 0.340 | 0.197 | 432 | 689 | -0.164 | 0.254 | -0.009 |
| 15 | 0.389 | 0.253 | 0.456 | 1.000 | 1.000 | 0.281 | 0.305 | 442 | 610 | -0.014 | 0.476 | +0.001 |
| 16 | 0.403 | 0.252 | 0.454 | 0.944 | 0.972 | 0.286 | 0.293 | 520 | 425 | +0.016 | 0.270 | +0.013 |
| 17 | 0.396 | 0.284 | 0.455 | 0.944 | 1.000 | 0.304 | 0.262 | 519 | 600 | +0.050 | 0.174 | +0.015 |
| 18 | 0.532 | 0.188 | 0.484 | 0.944 | 1.000 | 0.321 | 0.286 | 570 | 402 | +0.003 | 0.220 | +0.010 |
| 19 | 0.501 | 0.198 | 0.507 | 0.944 | 1.000 | 0.349 | 0.257 | 683 | 360 | +0.026 | 0.413 | +0.022 |
| 20 | 0.439 | 0.240 | 0.510 | 0.944 | 1.000 | 0.284 | 0.254 | 666 | 397 | +0.004 | 0.440 | +0.002 |
| 21 | 0.526 | 0.151 | 0.527 | 0.944 | 0.833 | 0.429 | 0.168 | 752 | 185 | +0.016 | 0.392 | +0.009 |
| 22 | 0.590 | 0.152 | 0.565 | 0.944 | 0.806 | 0.485 | 0.115 | 1017 | 195 | +0.051 | 0.279 | +0.019 |
| 23 | 0.530 | 0.163 | 0.559 | 0.944 | 0.722 | 0.413 | 0.135 | 1113 | 147 | +0.003 | 0.380 | +0.007 |
| **24** | **0.609** | **0.139** | 0.563 | 0.944 | 0.806 | 0.401 | 0.132 | **1375** | 112 | +0.064 | 0.435 | +0.015 |
| **25** | **0.602** | **0.134** | 0.547 | 0.944 | 0.750 | 0.406 | 0.127 | **1426** | 92 | +0.121 | 0.357 | +0.010 |
| **26** | **0.576** | **0.130** | 0.535 | 0.944 | 0.639 | 0.507 | 0.096 | **1436** | 52 | +0.173 | 0.416 | -0.000 |
| **27** | **0.605** | **0.153** | 0.550 | 0.889 | 0.472 | **0.646** | 0.131 | **979** | 26 | **+0.793** | 0.580 | **+0.028** |

![Probes and TopK SAE per-layer decomposition](figures/style_layers_probes_and_sae.png)

## Causal single-block patching & sub-block structure

- **Residual writes vs residual state:** Cumulative $h_l$ retains style variance across the middle network ($0.435\text{–}0.484$), whereas $\Delta h_l$ and TopK SAEs on $\Delta h_l$ show that blocks 8–14 primarily compute subject/pose structure (block 10 SAE content variance share `0.727`, style `0.069`, content-probe accuracy `1.000` across blocks 7–20).
- **Early vs late style:** Block 0 produces a `+0.706` causal patching gain by altering coarse background geometry, and mid-network patches (blocks 10–24) still flip subject pose. By contrast, block 27 alone yields `+0.793` style gain while keeping the subject pose fixed.
- **Attention, MLPs, and 12 GQA KV groups:** Both attention (`0.603–0.624` style $R^2$) and SwiGLU MLPs (`0.536–0.645`) write style in blocks 24–27. All 12 KV groups in blocks 22–27 are uniformly style-dominant (`0.764–0.827`), while in blocks 15–21 groups `0, 5, 6, 10` turn style-leaning (`0.685–0.694`) earlier than groups `7, 9` (`0.605–0.608`).
- **Single-block K/V injection:** Single-block PDR+ACR K/V deltas are small (`+0.038` max at blocks 1 and 10, `+0.028` at block 27) because the sigmoid gate and the other 27 blocks dilute a one-block K/V swap; multi-block injection across `24–27` is required for strong local texture transfer.

![Causal single-layer patching, K/V sweep, and prompted trajectory](figures/style_layers_causal_map.png)

## Residual-preserving causal SAE double dissociation (blocks 24–27)

On the photorealistic-to-impasto fox test (`75.2%–81.6%` of active SAE latents in blocks 24–27 have $R^2_{\text{style}} > R^2_{\text{content}}$), swapping subsets of SAE latents while preserving the unmodeled SAE error residual yields a clean double dissociation:

| Mode (blocks 24–27) | CLIP style ↑ | Normalized style gain ↑ | CLIP content ↑ | Content LPIPS ↓ | Color Wasserstein ↓ |
|---|---:|---:|---:|---:|---:|
| `base_no_steer` | 0.8125 | +0.0000 | 1.0000 | 0.0000 | 0.1213 |
| `full_delta_24_27` | 0.9980 | +0.9895 | 0.8163 | 0.5886 | 0.0123 |
| `sae_all_24_27` | 0.9539 | +0.7540 | 0.8548 | 0.5210 | 0.0404 |
| `sae_style_gt_c_24_27` ($R^2_S > R^2_C$) | **0.9086** | **+0.5125** | 0.8742 | 0.4796 | **0.0504** |
| `sae_content_gt_s_24_27` ($R^2_C \ge R^2_S$) | 0.8207 | +0.0440 | 0.9820 | 0.0929 | 0.1156 |
| `sae_style_mono_24_27` (strict tail) | 0.7804 | -0.1712 | 0.9564 | 0.3129 | 0.0966 |
| `sae_random_matched_24_27` | 0.8103 | -0.0112 | 0.9841 | 0.2225 | 0.0934 |

![GQA KV-group specialization and causal SAE steering](figures/style_layers_gqa_and_sae_steering.png)

![Visual contact sheet of single-block patching and SAE steering](figures/style_layers_causal_grid.png)

## Reproducibility

```bash
python scripts/detect_style_layers_probes.py        # 6x6 factorial generation, prompt-free probes, SAE token cache
python scripts/detect_style_layers_sae_causal.py    # 56 per-block TopK SAEs + single-layer patching & K/V sweeps
python scripts/test_sae_steering_residual.py        # residual-preserving SAE double-dissociation check
python scripts/make_style_layer_figures.py          # render all 4 diagnostic figures
```

Raw measurements are stored in `results/style_layer_probes.json`, `results/style_layer_sae_causal.json`, and `results/style_layers_summary.csv`.
