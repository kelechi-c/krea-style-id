"""StyleID++ (arXiv:2611.33323) for Krea 2 Turbo.

The implementation follows the paper's DiT formulation:

* Position-Decoupled Retrieval (PDR): content-query/style-key logits are computed
  *without* RoPE. Native text/image self-attention keeps RoPE.
* Affinity-Coherent Refinement (ACR): the content image self-attention graph
  selects one-hop neighbors. Each query keeps its own top-k style keys and the
  dominant style key of every neighbor, then receives adaptive, row-standard-
  deviation-scaled unary and affinity biases before a masked softmax.

Krea 2 Turbo specifics handled here:
* single-stream joint text/image sequence;
* 48 query heads / 12 key-value heads (4:1 GQA);
* sigmoid output gate and pre/post adaptive modulation;
* 8-step distilled flow-matching trajectory (fixed mu=1.15 by default).

No model weights are changed and no auxiliary network is trained.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Literal, Optional

import math
import torch
import torch.nn.functional as F
from diffusers.models.embeddings import apply_rotary_emb
from PIL import Image
from tqdm import tqdm

from .loader import decode_image_latents, encode_image_latents


@dataclass
class StyleIDConfig:
    """Configuration for Krea 2 Turbo StyleID / StyleID++."""

    height: int = 512
    width: int = 512
    num_steps: int = 8
    mu: float = 1.15
    prompt: str = ""
    seed: int = 0

    # Injection schedule. Layer indices are zero-based; Krea 2 has 28 blocks.
    inject_layers: tuple[int, ...] = field(default_factory=lambda: tuple(range(28)))
    inject_start: int = 0
    inject_end: int = 8

    # StyleID++ switches
    pdr: bool = True
    position_free_dims: int = 0  # >0: restrict style logits to leading position-free RoPE channels
    acr: bool = True
    kappa_q: Optional[int] = None  # default: max(16, N_content // 16)
    kappa_s: Optional[int] = None  # default: max(16, N_style // 16)
    lambda_self: float = 0.2
    lambda_aff: float = 0.2
    exclude_self_neighbors: bool = True

    # StyleID-compatible controls
    query_preservation: float = 0.0  # gamma in [0, 1]; cached content-Q fraction
    attn_temp: float = 1.0  # multiplies cross-image logits
    style_strength: float = 1.0  # blend injected and native image attention output
    init: Literal["content", "style", "noise"] = "content"
    init_adain: float = 0.0  # blend initial content latent statistics toward style
    text_to_style: bool = False  # let text queries read style K/V as well

    # Inversion controls
    inversion: Literal["euler", "midpoint", "fp2", "fp3"] = "fp3"
    trajectory: Literal["inversion", "forward_noising"] = "inversion"
    start_step: int = 0  # 0 = sigma 1.0; use 1-4 for content-preserving noised starts
    inversion_prompt: Optional[str] = None  # defaults to prompt

    # Runtime controls
    q_chunk: int = 512
    show_progress: bool = True


@dataclass
class BranchCache:
    """Per-step, per-layer recordings from one inverted image branch."""

    latents: list[torch.Tensor]
    q_pre: dict[tuple[int, int], torch.Tensor] = field(default_factory=dict)
    q_post: dict[tuple[int, int], torch.Tensor] = field(default_factory=dict)
    k_pre: dict[tuple[int, int], torch.Tensor] = field(default_factory=dict)
    k_post: dict[tuple[int, int], torch.Tensor] = field(default_factory=dict)
    v: dict[tuple[int, int], torch.Tensor] = field(default_factory=dict)


def krea2_sigmas(num_steps: int, mu: float = 1.15) -> list[float]:
    """Krea 2 Turbo's fixed-shift flow schedule, including t=0 and t=1."""
    ts = torch.linspace(1.0, 0.0, num_steps + 1)
    out = []
    for t in ts.tolist():
        if t <= 0.0:
            out.append(0.0)
        elif t >= 1.0:
            out.append(1.0)
        else:
            out.append(math.exp(mu) / (math.exp(mu) + (1.0 / t - 1.0)))
    return out


def make_position_ids(text_len: int, hp: int, wp: int, device: str = "cuda") -> torch.Tensor:
    txt_ids = torch.zeros(text_len, 3, device=device, dtype=torch.float32)
    ys = torch.arange(hp, device=device, dtype=torch.float32)[:, None].expand(hp, wp).reshape(-1)
    xs = torch.arange(wp, device=device, dtype=torch.float32)[None, :].expand(hp, wp).reshape(-1)
    img_ids = torch.stack([torch.zeros_like(ys), ys, xs], dim=-1)
    return torch.cat([txt_ids, img_ids], dim=0)


@torch.no_grad()
def prepare_text(pipe, prompt: str):
    prompt_embeds, prompt_mask = pipe.encode_prompt(prompt=prompt, device="cuda", num_images_per_prompt=1)
    tr = pipe.transformer
    fused = tr.txt_in(tr.text_fusion(prompt_embeds, attention_mask=prompt_mask[:, None, None, :]))
    return fused, prompt_mask


@torch.no_grad()
def native_velocity(pipe, x, fused_txt, full_attn_mask, rotary_emb, t_val: float) -> torch.Tensor:
    tr = pipe.transformer
    txt_len = fused_txt.shape[1]
    t_tensor = torch.tensor([t_val], device=x.device, dtype=x.dtype)
    temb = tr.time_embed(t_tensor, dtype=x.dtype)
    temb_mod = tr.time_mod_proj(F.gelu(temb, approximate="tanh"))
    h = torch.cat([fused_txt, tr.img_in(x)], dim=1)
    for blk in tr.transformer_blocks:
        h = blk(h, temb_mod, rotary_emb, full_attn_mask)
    return tr.final_layer(h[:, txt_len:], temb)


@torch.no_grad()
def invert_and_record(
    pipe,
    image: Image.Image,
    cfg: StyleIDConfig,
    fused_txt: torch.Tensor,
    prompt_mask: torch.Tensor,
    record_content_queries: bool = False,
    noise_seed: Optional[int] = None,
) -> BranchCache:
    """Invert or forward-noise an image and record attention features per step/layer."""
    tr = pipe.transformer
    x0, (hp, wp) = encode_image_latents(pipe, image, cfg.height, cfg.width)
    img_len = hp * wp
    txt_len = fused_txt.shape[1]
    sigmas = krea2_sigmas(cfg.num_steps, cfg.mu)
    pos_ids = make_position_ids(txt_len, hp, wp)
    rotary_emb = tr.rotary_emb(pos_ids)
    img_mask = prompt_mask.new_ones((1, img_len))
    full_attn_mask = torch.cat([prompt_mask, img_mask], dim=1)[:, None, None, :]

    latents: list[Optional[torch.Tensor]] = [None] * (cfg.num_steps + 1)
    latents[cfg.num_steps] = x0.clone()
    if cfg.trajectory == "forward_noising":
        seed = cfg.seed if noise_seed is None else noise_seed
        noise = torch.randn(
            x0.shape, device=x0.device, dtype=x0.dtype,
            generator=torch.Generator("cuda").manual_seed(seed),
        )
        for k, sigma in enumerate(sigmas):
            # Rectified-flow interpolation: sigma=1 is noise, sigma=0 is clean.
            latents[k] = ((1.0 - sigma) * x0.float() + sigma * noise.float()).to(x0.dtype)
    else:
        iterator = range(cfg.num_steps - 1, -1, -1)
        if cfg.show_progress:
            iterator = tqdm(iterator, total=cfg.num_steps, desc="Inverting image", leave=False)
        x = x0.clone()
        for k in iterator:
            t_low, t_high = sigmas[k + 1], sigmas[k]
            dt = t_high - t_low
            if cfg.inversion == "euler":
                v = native_velocity(pipe, x, fused_txt, full_attn_mask, rotary_emb, t_low)
                x = x + dt * v
            elif cfg.inversion == "midpoint":
                v1 = native_velocity(pipe, x, fused_txt, full_attn_mask, rotary_emb, t_low)
                x_mid = x + 0.5 * dt * v1
                v_mid = native_velocity(pipe, x_mid, fused_txt, full_attn_mask, rotary_emb, 0.5 * (t_low + t_high))
                x = x + dt * v_mid
            else:
                n_iter = 2 if cfg.inversion == "fp2" else 3
                x_est = x.clone()
                for _ in range(n_iter):
                    # Exact inverse of the forward Euler update uses the source-time
                    # velocity v(x_{t_high}, t_low), not the destination-time velocity.
                    v_est = native_velocity(pipe, x_est, fused_txt, full_attn_mask, rotary_emb, t_low)
                    x_est = x + dt * v_est
                x = x_est
            latents[k] = x.clone()

    cache = BranchCache(latents=[t for t in latents if t is not None])
    for s_idx in range(cfg.num_steps):
        t_tensor = torch.tensor([sigmas[s_idx]], device="cuda", dtype=torch.bfloat16)
        temb = tr.time_embed(t_tensor, dtype=torch.bfloat16)
        temb_mod = tr.time_mod_proj(F.gelu(temb, approximate="tanh"))
        h = torch.cat([fused_txt, tr.img_in(cache.latents[s_idx])], dim=1)
        for l_idx, blk in enumerate(tr.transformer_blocks):
            if l_idx in cfg.inject_layers:
                mod = temb_mod.unflatten(-1, (6, -1)) + blk.scale_shift_table
                prescale, preshift, _, _, _, _ = mod.unbind(-2)
                h_norm = (1.0 + prescale) * blk.norm1(h) + preshift
                attn = blk.attn
                q_pre = attn.norm_q(attn.to_q(h_norm).unflatten(-1, (attn.num_heads, attn.head_dim)))
                k_pre = attn.norm_k(attn.to_k(h_norm).unflatten(-1, (attn.num_kv_heads, attn.head_dim)))
                v = attn.to_v(h_norm).unflatten(-1, (attn.num_kv_heads, attn.head_dim))
                q_post = apply_rotary_emb(q_pre, rotary_emb, sequence_dim=1)
                k_post = apply_rotary_emb(k_pre, rotary_emb, sequence_dim=1)
                if record_content_queries:
                    cache.q_pre[(s_idx, l_idx)] = q_pre[:, txt_len:].cpu()
                    cache.q_post[(s_idx, l_idx)] = q_post[:, txt_len:].cpu()
                cache.k_pre[(s_idx, l_idx)] = k_pre[:, txt_len:].cpu()
                cache.k_post[(s_idx, l_idx)] = k_post[:, txt_len:].cpu()
                cache.v[(s_idx, l_idx)] = v[:, txt_len:].cpu()
            h = blk(h, temb_mod, rotary_emb, full_attn_mask)
    return cache


def _repeat_gqa(x: torch.Tensor, num_heads: int) -> torch.Tensor:
    # x: (B, L, Hkv, D) -> (B, L, Hq, D)
    if x.shape[2] == num_heads:
        return x
    return x.repeat_interleave(num_heads // x.shape[2], dim=2)


def _initial_adain(x_content: torch.Tensor, x_style: torch.Tensor, amount: float) -> torch.Tensor:
    if amount <= 0:
        return x_content
    mu_c = x_content.float().mean(dim=1, keepdim=True)
    sd_c = x_content.float().std(dim=1, keepdim=True).clamp_min(1e-5)
    mu_s = x_style.float().mean(dim=1, keepdim=True)
    sd_s = x_style.float().std(dim=1, keepdim=True).clamp_min(1e-5)
    normalized = (x_content.float() - mu_c) / sd_c
    styled = normalized * sd_s + mu_s
    return torch.lerp(x_content.float(), styled, amount).to(x_content.dtype)


@torch.no_grad()
def _text_attention(
    q_txt: torch.Tensor,
    k_txt: torch.Tensor,
    v_txt: torch.Tensor,
    txt_valid: torch.Tensor,
    k_style: Optional[torch.Tensor] = None,
    v_style: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Text queries with native text self-attention, optionally plus style K/V."""
    # Inputs are (H, L, D), without batch.
    if k_style is not None:
        k = torch.cat([k_txt, k_style], dim=1)
        v = torch.cat([v_txt, v_style], dim=1)
        valid = torch.cat([txt_valid, txt_valid.new_ones(k_style.shape[1], dtype=torch.bool)], dim=0)
    else:
        k, v, valid = k_txt, v_txt, txt_valid
    logits = torch.matmul(q_txt.float(), k.float().transpose(1, 2)) / math.sqrt(q_txt.shape[-1])
    logits = logits.masked_fill(~valid[None, None, :], -1e9)
    probs = F.softmax(logits, dim=-1)
    return torch.matmul(probs, v.float()).to(v.dtype)


@torch.no_grad()
def _style_attention(
    q_img: torch.Tensor,
    q_img_native: torch.Tensor,
    k_img_native: torch.Tensor,
    v_img_native: torch.Tensor,
    k_style: torch.Tensor,
    v_style: torch.Tensor,
    cfg: StyleIDConfig,
    kappa_q: int,
    kappa_s: int,
    k_text: Optional[torch.Tensor] = None,
    v_text: Optional[torch.Tensor] = None,
    text_valid: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Image queries attending to text keys plus style-image K/V.

    Krea 2 is a single-stream MMDiT: removing text keys from image queries would
    discard prompt conditioning. Text logits therefore use native RoPE features,
    while only the style-image logits use PDR and ACR.
    """
    H, N, D = q_img.shape
    Ns = k_style.shape[1]
    retrieval_dims = cfg.position_free_dims if cfg.position_free_dims > 0 else D
    q_retrieval = q_img[..., :retrieval_dims]
    k_retrieval = k_style[..., :retrieval_dims]
    scale = cfg.attn_temp / math.sqrt(retrieval_dims)
    q_chunk = max(1, min(cfg.q_chunk, N))
    has_text = k_text is not None

    def text_logits(start: int, end: int) -> Optional[torch.Tensor]:
        if not has_text:
            return None
        q_native = q_img_native[:, start:end].float()
        logits = torch.matmul(q_native, k_text.float().transpose(1, 2)) / math.sqrt(D)
        if text_valid is not None:
            logits = logits.masked_fill(~text_valid[None, None, :], -1e9)
        return logits

    def combine(start: int, end: int, style_logits: torch.Tensor) -> torch.Tensor:
        tl = text_logits(start, end)
        if tl is None:
            probs = F.softmax(style_logits, dim=-1)
            return torch.matmul(probs, v_style.float())
        logits = torch.cat([tl, style_logits], dim=-1)
        probs = F.softmax(logits, dim=-1)
        values = torch.cat([v_text.float(), v_style.float()], dim=1)
        return torch.matmul(probs, values)

    if not cfg.acr:
        out_chunks = []
        for start in range(0, N, q_chunk):
            end = min(start + q_chunk, N)
            q = q_retrieval[:, start:end].float()
            logits = torch.matmul(q, k_retrieval.float().transpose(1, 2)) * scale
            out_chunks.append(combine(start, end, logits))
        return torch.cat(out_chunks, dim=1).to(v_style.dtype)

    # Pass 1: row statistics, self top-k, dominant style key, content neighbors.
    sigma_all = torch.empty((H, N), device=q_img.device, dtype=torch.float32)
    mode_all = torch.empty((H, N), device=q_img.device, dtype=torch.long)
    self_topk_all = torch.empty((H, N, kappa_s), device=q_img.device, dtype=torch.long)
    neigh_all = torch.empty((H, N, kappa_q), device=q_img.device, dtype=torch.long)

    for start in range(0, N, q_chunk):
        end = min(start + q_chunk, N)
        q = q_retrieval[:, start:end].float()
        logits = torch.matmul(q, k_retrieval.float().transpose(1, 2)) * scale
        sigma_all[:, start:end] = logits.std(dim=-1)
        mode_all[:, start:end] = logits.argmax(dim=-1)
        self_topk_all[:, start:end] = logits.topk(kappa_s, dim=-1).indices

        q_native = q_img_native[:, start:end].float()
        affinity_logits = torch.matmul(q_native, k_img_native.float().transpose(1, 2)) / math.sqrt(D)
        if cfg.exclude_self_neighbors:
            affinity_logits[:, torch.arange(end - start), torch.arange(start, end)] = -1e9
        affinity = F.softmax(affinity_logits, dim=-1)
        neigh_all[:, start:end] = affinity.topk(kappa_q, dim=-1).indices

    # Pass 2: masked, adaptively biased softmax over text + candidate style keys.
    out_chunks = []
    for start in range(0, N, q_chunk):
        end = min(start + q_chunk, N)
        width = end - start
        q = q_retrieval[:, start:end].float()
        logits = torch.matmul(q, k_retrieval.float().transpose(1, 2)) * scale

        self_idx = self_topk_all[:, start:end]
        neigh_idx = neigh_all[:, start:end]
        neigh_modes = torch.gather(mode_all[:, None, :].expand(H, width, N), 2, neigh_idx)

        self_mask = torch.zeros_like(logits, dtype=torch.bool)
        self_mask.scatter_(2, self_idx, True)
        aff_mask = torch.zeros_like(logits, dtype=torch.bool)
        aff_mask.scatter_(2, neigh_modes, True)
        candidate = self_mask | aff_mask

        sigma = sigma_all[:, start:end].unsqueeze(-1)
        refined = logits + cfg.lambda_self * sigma * self_mask.float() + cfg.lambda_aff * sigma * aff_mask.float()
        refined = refined.masked_fill(~candidate, -1e9)
        out_chunks.append(combine(start, end, refined))

    return torch.cat(out_chunks, dim=1).to(v_style.dtype)


@torch.no_grad()
def style_transfer(
    pipe,
    content_image: Image.Image,
    style_image: Image.Image,
    cfg: Optional[StyleIDConfig] = None,
    content_cache: Optional[BranchCache] = None,
    style_cache: Optional[BranchCache] = None,
    style_token_block: Optional[torch.Tensor] = None,
) -> tuple[Image.Image, dict]:
    """Run StyleID or StyleID++ on a content/style image pair.

    Returns the decoded RGB image and a small metadata dictionary. Caches can be
    reused for parameter sweeps on the same image pair and inversion settings.
    """
    cfg = cfg or StyleIDConfig()
    tr = pipe.transformer
    inv_prompt = cfg.prompt if cfg.inversion_prompt is None else cfg.inversion_prompt
    inv_fused_txt, inv_prompt_mask = prepare_text(pipe, inv_prompt)
    fused_txt, prompt_mask = prepare_text(pipe, cfg.prompt)
    if style_token_block is not None:
        block = style_token_block.to(device=fused_txt.device, dtype=fused_txt.dtype)
        fused_txt = torch.cat([fused_txt, block], dim=1)
        prompt_mask = torch.cat([prompt_mask, prompt_mask.new_ones((1, block.shape[1]))], dim=1)
    txt_len = fused_txt.shape[1]
    hp, wp = cfg.height // 16, cfg.width // 16
    img_len = hp * wp
    sigmas = krea2_sigmas(cfg.num_steps, cfg.mu)
    pos_ids = make_position_ids(txt_len, hp, wp)
    rotary_emb = tr.rotary_emb(pos_ids)
    img_mask = prompt_mask.new_ones((1, img_len))
    full_attn_mask = torch.cat([prompt_mask, img_mask], dim=1)[:, None, None, :]

    if content_cache is None:
        content_cache = invert_and_record(
            pipe, content_image, cfg, inv_fused_txt, inv_prompt_mask,
            record_content_queries=cfg.query_preservation > 0,
            noise_seed=cfg.seed,
        )
    if style_cache is None:
        style_cache = invert_and_record(
            pipe, style_image, cfg, inv_fused_txt, inv_prompt_mask,
            noise_seed=cfg.seed + 1,
        )

    start_step = max(0, min(cfg.start_step, cfg.num_steps - 1))
    if cfg.init == "content":
        x = content_cache.latents[start_step].clone()
    elif cfg.init == "style":
        x = style_cache.latents[start_step].clone()
    else:
        noise = torch.randn(
            (1, 16, cfg.height // 8, cfg.width // 8),
            device="cuda", dtype=content_cache.latents[0].dtype,
            generator=torch.Generator("cuda").manual_seed(cfg.seed),
        )
        x = pipe._pack_latents(noise, 1, 16, cfg.height // 8, cfg.width // 8)
    x = _initial_adain(x, style_cache.latents[start_step], cfg.init_adain)

    n_content = x.shape[1]
    n_style = style_cache.latents[0].shape[1]
    kappa_q = cfg.kappa_q or max(16, n_content // 16)
    kappa_s = cfg.kappa_s or max(16, n_style // 16)
    kappa_q = min(kappa_q, n_content - (1 if cfg.exclude_self_neighbors else 0))
    kappa_s = min(kappa_s, n_style)

    iterator = range(start_step, cfg.num_steps)
    if cfg.show_progress:
        iterator = tqdm(iterator, total=cfg.num_steps - start_step, desc="StyleID++ denoising", leave=False)
    for s_idx in iterator:
        t_curr, t_next = sigmas[s_idx], sigmas[s_idx + 1]
        t_tensor = torch.tensor([t_curr], device="cuda", dtype=torch.bfloat16)
        temb = tr.time_embed(t_tensor, dtype=torch.bfloat16)
        temb_mod = tr.time_mod_proj(F.gelu(temb, approximate="tanh"))
        h = torch.cat([fused_txt, tr.img_in(x)], dim=1)

        for l_idx, blk in enumerate(tr.transformer_blocks):
            should_inject = (
                l_idx in cfg.inject_layers
                and cfg.inject_start <= s_idx < cfg.inject_end
            )
            if not should_inject:
                h = blk(h, temb_mod, rotary_emb, full_attn_mask)
                continue

            mod = temb_mod.unflatten(-1, (6, -1)) + blk.scale_shift_table
            prescale, preshift, pregate, postscale, postshift, postgate = mod.unbind(-2)
            h_norm = (1.0 + prescale) * blk.norm1(h) + preshift
            attn = blk.attn
            q_pre = attn.norm_q(attn.to_q(h_norm).unflatten(-1, (attn.num_heads, attn.head_dim)))
            k_pre_self = attn.norm_k(attn.to_k(h_norm).unflatten(-1, (attn.num_kv_heads, attn.head_dim)))
            v_self = attn.to_v(h_norm).unflatten(-1, (attn.num_kv_heads, attn.head_dim))
            gate_raw = attn.to_gate(h_norm)
            q_post = apply_rotary_emb(q_pre, rotary_emb, sequence_dim=1)
            k_post_self = apply_rotary_emb(k_pre_self, rotary_emb, sequence_dim=1)

            q_pre = _repeat_gqa(q_pre, attn.num_heads)
            q_post = _repeat_gqa(q_post, attn.num_heads)
            k_pre_self = _repeat_gqa(k_pre_self, attn.num_heads)
            k_post_self = _repeat_gqa(k_post_self, attn.num_heads)
            v_self = _repeat_gqa(v_self, attn.num_heads)

            use_pre_rope = cfg.pdr or cfg.position_free_dims > 0
            k_style = (style_cache.k_pre if use_pre_rope else style_cache.k_post)[(s_idx, l_idx)].cuda()
            v_style = style_cache.v[(s_idx, l_idx)].cuda()
            # Convert every attention operand to (heads, sequence, head_dim).
            k_style = _repeat_gqa(k_style, attn.num_heads)[0].permute(1, 0, 2).float()
            v_style = _repeat_gqa(v_style, attn.num_heads)[0].permute(1, 0, 2)

            # Text stream: native text self-attention, optionally plus style K/V.
            q_txt = q_post[0, :txt_len].permute(1, 0, 2)
            k_txt = k_post_self[0, :txt_len].permute(1, 0, 2)
            v_txt = v_self[0, :txt_len].permute(1, 0, 2)
            out_txt = _text_attention(
                q_txt, k_txt, v_txt, prompt_mask[0],
                k_style=k_style if cfg.text_to_style else None,
                v_style=v_style if cfg.text_to_style else None,
            )

            # Image stream: query preservation uses the inverted content branch.
            q_img_native = q_post[0, txt_len:].permute(1, 0, 2)
            q_img = (q_pre if use_pre_rope else q_post)[0, txt_len:].permute(1, 0, 2)
            if cfg.query_preservation > 0:
                cached_q = (content_cache.q_pre if use_pre_rope else content_cache.q_post)[(s_idx, l_idx)].cuda()[0]
                cached_q = cached_q.permute(1, 0, 2)
                q_img = torch.lerp(q_img, cached_q, cfg.query_preservation)

            k_img_native = k_post_self[0, txt_len:].permute(1, 0, 2)
            v_img_native = v_self[0, txt_len:].permute(1, 0, 2)
            out_style = _style_attention(
                q_img, q_img_native, k_img_native, v_img_native,
                k_style, v_style, cfg, kappa_q, kappa_s,
                k_text=k_txt, v_text=v_txt, text_valid=prompt_mask[0],
            )

            if cfg.style_strength < 1.0:
                native_logits_img = torch.matmul(q_img_native.float(), k_img_native.float().transpose(1, 2)) / math.sqrt(attn.head_dim)
                native_logits_txt = torch.matmul(q_img_native.float(), k_txt.float().transpose(1, 2)) / math.sqrt(attn.head_dim)
                native_logits_txt = native_logits_txt.masked_fill(~prompt_mask[0][None, None, :], -1e9)
                native_logits = torch.cat([native_logits_txt, native_logits_img], dim=-1)
                native_probs = F.softmax(native_logits, dim=-1)
                native_values = torch.cat([v_txt.float(), v_img_native.float()], dim=1)
                out_native = torch.matmul(native_probs, native_values).to(out_style.dtype)
                out_img = torch.lerp(out_native, out_style, cfg.style_strength)
            else:
                out_img = out_style

            out = torch.cat([out_txt, out_img], dim=1).unsqueeze(0)  # (1, H, L, D)
            out = out.permute(0, 2, 1, 3).flatten(2, 3)  # (1, L, H*D)
            out = attn.to_out[0](out * torch.sigmoid(gate_raw))
            h = h + pregate * out
            h = h + postgate * blk.ff((1.0 + postscale) * blk.norm2(h) + postshift)

        v_pred = tr.final_layer(h[:, txt_len:], temb)
        x = x + (t_next - t_curr) * v_pred

    image = decode_image_latents(pipe, x, (hp, wp))
    meta = {
        "pdr": cfg.pdr,
        "position_free_dims": cfg.position_free_dims,
        "global_style_tokens": 0 if style_token_block is None else int(style_token_block.shape[1]),
        "acr": cfg.acr,
        "layers": list(cfg.inject_layers),
        "inject_interval": [cfg.inject_start, cfg.inject_end],
        "kappa_q": kappa_q,
        "kappa_s": kappa_s,
        "lambda_self": cfg.lambda_self,
        "lambda_aff": cfg.lambda_aff,
        "query_preservation": cfg.query_preservation,
        "attn_temp": cfg.attn_temp,
        "style_strength": cfg.style_strength,
        "init": cfg.init,
        "init_adain": cfg.init_adain,
        "inversion": cfg.inversion,
        "trajectory": cfg.trajectory,
        "start_step": start_step,
        "resolution": [cfg.height, cfg.width],
        "steps": cfg.num_steps,
    }
    return image, meta
