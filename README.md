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
python scripts/diagnose_krea2.py       # surgical internal diagnosis
python scripts/validate_pipeline.py    # custom forward vs diffusers oracle
python scripts/benchmark_styleid.py    # multi-pair methods + style-swap leakage
```

Outputs are written under `outputs/` in the workspace. The scripts record comparison tables through Qualia when run inside a Qualia runtime.

## Repository layout

- `krea_style_id/loader.py` — checkpoint loading, key remapping, VAE latent packing
- `krea_style_id/styleid_pp.py` — inversion/forward-noising, PDR, ACR, hybrid transfer
- `krea_style_id/sref.py` — Chameleon/Lyra image-to-style-token adapter
- `krea_style_id/metrics.py` — LPIPS, CLIP, PSNR, color and swap metrics
- `scripts/` — diagnosis, validation, benchmark and ablation scripts

## Reference

Chun Xie and Itaru Kitahara. *StyleID++: Position-Decoupled and Structure-Coherent Style Retrieval across Diffusion Architectures*. arXiv:2611.33323, 2026.

This is an independent implementation for Krea 2 Turbo, not the authors' official code.
