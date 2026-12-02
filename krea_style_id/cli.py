"""Command-line interface for Krea 2 Turbo StyleID++."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

from .loader import load_krea2_turbo
from .styleid_pp import StyleIDConfig, style_transfer


def parse_layers(value: str) -> tuple[int, ...]:
    if value.lower() in {"all", "*"}:
        return tuple(range(28))
    if ":" in value:
        start, end = value.split(":", 1)
        return tuple(range(int(start), int(end)))
    return tuple(int(x) for x in value.split(",") if x.strip())


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--content", required=True, type=Path)
    p.add_argument("--style", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--prompt", default="")
    p.add_argument("--inversion-prompt", default=None)
    p.add_argument("--height", type=int, default=512)
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--trajectory", choices=["inversion", "forward_noising"], default="forward_noising")
    p.add_argument("--inversion", choices=["euler", "midpoint", "fp2", "fp3"], default="fp3")
    p.add_argument("--start-step", type=int, default=4)
    p.add_argument("--inject-start", type=int, default=4)
    p.add_argument("--inject-end", type=int, default=8)
    p.add_argument("--layers", default="24:28", help="all, start:end, or comma-separated zero-based blocks")
    p.add_argument("--native-rope", action="store_true", help="disable PDR")
    p.add_argument("--no-acr", action="store_true")
    p.add_argument("--kappa-q", type=int, default=None)
    p.add_argument("--kappa-s", type=int, default=None)
    p.add_argument("--lambda-self", type=float, default=0.2)
    p.add_argument("--lambda-aff", type=float, default=0.2)
    p.add_argument("--query-preservation", type=float, default=0.0)
    p.add_argument("--attn-temp", type=float, default=1.0)
    p.add_argument("--style-strength", type=float, default=1.0)
    p.add_argument("--position-free-dims", type=int, default=0)
    p.add_argument("--init", choices=["content", "style", "noise"], default="content")
    p.add_argument("--init-adain", type=float, default=0.0)
    p.add_argument("--text-to-style", action="store_true")
    p.add_argument("--global-style-tokens", action="store_true", help="append Chameleon/Lyra image-derived style tokens")
    p.add_argument("--global-strength", type=float, default=6.0)
    p.add_argument("--model-repo", default="CalamitousFelicitousness/Krea-2-Turbo-Diffusers")
    p.add_argument("--cache-dir", default="/home/user/hf_cache")
    p.add_argument("--metadata", type=Path, default=None)
    return p


def main() -> None:
    args = build_parser().parse_args()
    pipe = load_krea2_turbo(repo_id=args.model_repo, cache_dir=args.cache_dir)
    content = Image.open(args.content).convert("RGB")
    style = Image.open(args.style).convert("RGB")
    token_block = None
    if args.global_style_tokens:
        from .sref import SrefAdapter

        adapter = SrefAdapter.from_pretrained(cache_dir=args.cache_dir)
        token_block = adapter.block_from_image(pipe, style, strength=args.global_strength)

    cfg = StyleIDConfig(
        height=args.height,
        width=args.width,
        num_steps=args.steps,
        prompt=args.prompt,
        inversion_prompt=args.inversion_prompt,
        seed=args.seed,
        inject_layers=parse_layers(args.layers),
        inject_start=args.inject_start,
        inject_end=args.inject_end,
        pdr=not args.native_rope,
        position_free_dims=args.position_free_dims,
        acr=not args.no_acr,
        kappa_q=args.kappa_q,
        kappa_s=args.kappa_s,
        lambda_self=args.lambda_self,
        lambda_aff=args.lambda_aff,
        query_preservation=args.query_preservation,
        attn_temp=args.attn_temp,
        style_strength=args.style_strength,
        init=args.init,
        init_adain=args.init_adain,
        text_to_style=args.text_to_style,
        inversion=args.inversion,
        trajectory=args.trajectory,
        start_step=args.start_step,
    )
    image, metadata = style_transfer(pipe, content, style, cfg, style_token_block=token_block)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    image.save(args.output)
    if args.metadata:
        args.metadata.write_text(json.dumps(metadata, indent=2))
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
