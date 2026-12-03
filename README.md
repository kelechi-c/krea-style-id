# krea-style-id

Training-free style transfer for **Krea 2 Turbo**, with a from-scratch implementation of **StyleID++** ([arXiv:2611.33323](https://arxiv.org/abs/2611.33323)) and Krea-specific controls for reference-based generation.

The package operates directly on Krea 2's single-stream MMDiT attention: 28 blocks, 48 query heads, 12 key/value heads, QK normalization, sigmoid output gates, and three-axis RoPE. No DiT weights are changed and no style network is trained.

## Implemented methods

- **StyleID injection:** content queries retrieve style keys and values recorded from a reference trajectory.
- **Position-Decoupled Retrieval (PDR):** cross-image content-query/style-key logits omit RoPE; native text and image paths keep it.
- **Affinity-Coherent Refinement (ACR):** the content self-attention graph supplies one-hop neighbors; each query's top style keys and its neighbors' dominant keys receive row-standard-deviation-scaled unary and affinity biases before a masked softmax.
- **Krea 2 controls:** intermediate forward-noised starts, layer/step windows, query preservation, attention temperature, initial-latent AdaIN, style-strength blending, optional text-to-style attention, and position-free RoPE-channel retrieval.
- **Hybrid referencing:** optional 108-token global style conditioning from the cleaned [Chameleon/Lyra Krea 2 adapter](https://huggingface.co/tensorkelechi/krea2-style-adapter-fix), combined with local StyleID++ texture retrieval.
- **Diagnostics:** per-layer RoPE leakage, inversion reconstruction, causal layer windows, and content/style metrics.

## Installation

Use a CUDA environment with Python 3.12. The default checkpoint source is the ungated Diffusers conversion `CalamitousFelicitousness/Krea-2-Turbo-Diffusers`; the loader also remaps native `krea-ai/krea-2` checkpoint keys.

```bash
pip install -e .
# Optional: download the six content photos and six public-domain style references
python scripts/fetch_benchmark_images.py
```

Krea 2 and the Qwen-Image VAE/Qwen3-VL encoder remain subject to their own licenses. The cleaned style adapter is research/non-commercial; check its model card before use.

## Quick start

```python
from PIL import Image
from krea_style_id import load_krea2_turbo
from krea_style_id.styleid_pp import StyleIDConfig, style_transfer

pipe = load_krea2_turbo()
content = Image.open("benchmark_images/content/fox.jpg")
style = Image.open("benchmark_images/style/starry_night.jpg")

cfg = StyleIDConfig(
    height=512,
    width=512,
    trajectory="forward_noising",  # practical on the 8-step distilled checkpoint
    start_step=4,
    inject_start=4,
    inject_layers=tuple(range(24, 28)),
    pdr=True,
    acr=True,
)
image, metadata = style_transfer(pipe, content, style, cfg)
image.save("fox_starry_styleidpp.png")
```

For the paper's full-trajectory formulation, use `trajectory="inversion"`, `start_step=0`, `inject_start=0`, and `inject_layers=tuple(range(28))`. On Krea 2 Turbo, full injection can destroy content structure; the layer-window and intermediate-start controls are provided because the distilled 8-step trajectory is much coarser than the FLUX/SDXL settings used in the paper.

## CLI

```bash
krea-style-id \
  --content benchmark_images/content/fox.jpg \
  --style benchmark_images/style/starry_night.jpg \
  --output outputs/fox_starry.png \
  --prompt "a red fox standing in fresh snow" \
  --trajectory forward_noising --start-step 4 \
  --layers 24:28 --inject-start 4

# Add image-derived global style tokens alongside local PDR+ACR retrieval
krea-style-id \
  --content benchmark_images/content/fox.jpg \
  --style benchmark_images/style/starry_night.jpg \
  --output outputs/fox_hybrid.png \
  --global-style-tokens --global-strength 6.0
```

Useful controls:

| Option | Meaning |
|---|---|
| `--native-rope` | Disable PDR and use native RoPE for style retrieval |
| `--no-acr` | Disable affinity-coherent refinement |
| `--layers 24:28` | Inject only blocks 24–27 |
| `--query-preservation 0.5` | Mix current queries with inverted content queries |
| `--position-free-dims 64` | Restrict style matching to the leading position-free RoPE channels |
| `--style-strength 0.5` | Blend injected attention with native joint self-attention |
| `--init-adain 0.5` | Move initial latent channel statistics toward the style reference |

## Reproduce the research runs

```bash
python scripts/diagnose_krea2.py                # surgical internal diagnosis
python scripts/validate_pipeline.py             # custom forward vs diffusers oracle
python scripts/benchmark_styleid.py             # multi-pair methods + style-swap leakage
python scripts/detect_style_layers_probes.py    # 6x6 factorial probes & SAE token cache
python scripts/detect_style_layers_sae_causal.py # 56 TopK SAEs + 28-block causal sweeps
python scripts/test_sae_steering_residual.py    # residual-preserving SAE double dissociation
python scripts/make_style_layer_figures.py      # render style-layer detection figures
```

Outputs are written under `outputs/` in the workspace. The scripts record comparison tables through Qualia when run inside a Qualia runtime.

## Repository layout

- `krea_style_id/loader.py` — checkpoint loading, key remapping, VAE latent packing
- `krea_style_id/styleid_pp.py` — inversion/forward-noising, PDR, ACR, hybrid transfer
- `krea_style_id/sref.py` — Chameleon/Lyra image-to-style-token adapter
- `krea_style_id/metrics.py` — LPIPS, CLIP, PSNR, color and swap metrics
- `scripts/` — diagnosis, validation, benchmark, SAE/probe style-layer detection, and ablation scripts
- `docs/style_layers.md` — full 28-block DiT style-layer detection report, tables, and figures
- `docs/results/` — machine-readable JSON/CSV measurements (`style_layers_summary.csv`, `style_layer_probes.json`, `style_layer_sae_causal.json`, `benchmark_results.json`, `krea2_diagnosis.json`)
- `docs/figures/` — diagnostic and benchmark figures

## DiT style-layer detection (blocks 24–27)

Prompt-free visual probing (6×6 balanced factorial set + 12 real images), 56 per-block TopK SAEs ($M=8{,}192, k=32$), single-block causal patching, and residual-preserving SAE steering show a sharp U-shaped functional split across the 28 blocks:

- **Blocks 0–1 (early raw visual/layout):** high visual style variance ($R^2_{\text{style}} = 0.685\text{–}0.757$), but block 0 patching alters coarse background geometry (+0.706 style gain, LPIPS 0.610).
- **Blocks 8–14 (semantic content core):** content variance peaks at blocks 10–11 ($R^2_{\text{content}} = 0.476\text{–}0.500$, block 10 SAE content share 0.727, 752 content-monosemantic latents in block 11, 100% content-probe accuracy across blocks 7–20); patching flips subject pose.
- **Blocks 24–27 (transferable style hub):** 979–1,436 monosemantic style latents per block (75.2–81.6% of active latents style-leaning), $R^2_{\text{style}} = 0.576\text{–}0.609$, and block 27 alone delivers +0.793 causal style gain with fixed pose. Swapping only style-leaning SAE latents ($R^2_S > R^2_C$) in blocks 24–27 yields +0.5125 style gain vs +0.0440 for content-leaning latents ($R^2_C \ge R^2_S$).

![Probes and TopK SAE per-layer decomposition](docs/figures/style_layers_probes_and_sae.png)

See [docs/style_layers.md](docs/style_layers.md) for all 28 block metrics, GQA KV-group heatmaps, and causal SAE grids.

## Benchmark snapshot

Means over four real content–style pairs at 512×512. Lower content LPIPS and swap LPIPS are better; higher CLIP similarities are better. Swap LPIPS compares outputs from the original and a top/bottom-swapped style reference.

| Method | Content LPIPS ↓ | Content CLIP ↑ | Style CLIP ↑ | Swap LPIPS ↓ |
|---|---:|---:|---:|---:|
| Native RoPE, all blocks | 0.930 | 0.265 | **0.864** | 0.730 |
| PDR, all blocks | 1.158 | 0.166 | 0.391 | 0.114 |
| StyleID++, all blocks | 1.071 | 0.215 | 0.423 | 0.205 |
| PDR, blocks 24–27 | 0.747 | 0.411 | 0.481 | **0.072** |
| StyleID++, blocks 24–27 | 0.712 | 0.416 | 0.473 | 0.109 |
| StyleID++ late + query preservation | 0.660 | 0.444 | 0.462 | 0.080 |
| Global style tokens | **0.535** | **0.611** | 0.402 | 0.189 |
| Soft global/local hybrid | 0.556 | 0.560 | 0.433 | 0.138 |

Native RoPE has the highest style CLIP but copies reference layout. Late PDR has the lowest swap sensitivity among the content-preserving methods. Global tokens have the highest simple content-plus-style CLIP sum; the soft hybrid is the most useful compromise when local texture is also required.

![Style-transfer method comparison](docs/figures/method_grid.png)

The full surgical diagnosis, equations, causal layer map, inversion controls, and ablations are in the [sciel_lab report](https://github.com/kelechi-c/sciel/blob/main/sciel_lab/articles/krea2-styleidpp-surgical-diagnosis.md). Machine-readable results are in `docs/results/`.

## Reference

Chun Xie and Itaru Kitahara. *StyleID++: Position-Decoupled and Structure-Coherent Style Retrieval across Diffusion Architectures*. arXiv:2611.33323, 2026.

This is an independent implementation for Krea 2 Turbo, not the authors' official code.
