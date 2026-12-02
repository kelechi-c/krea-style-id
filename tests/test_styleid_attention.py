"""Small CPU tests for the StyleID++ attention algebra."""
from __future__ import annotations

import torch

from krea_style_id.styleid_pp import StyleIDConfig, _style_attention


def _inputs(heads=2, n=16, ns=12, d=8):
    g = torch.Generator().manual_seed(0)
    q = torch.randn(heads, n, d, generator=g)
    k = torch.randn(heads, n, d, generator=g)
    v = torch.randn(heads, n, d, generator=g)
    ks = torch.randn(heads, ns, d, generator=g)
    vs = torch.randn(heads, ns, d, generator=g)
    return q, k, v, ks, vs


def test_style_attention_shape_without_acr():
    q, k, v, ks, vs = _inputs()
    cfg = StyleIDConfig(acr=False, q_chunk=4)
    out = _style_attention(q, q, k, v, ks, vs, cfg, kappa_q=4, kappa_s=4)
    assert out.shape == q.shape
    assert torch.isfinite(out).all()


def test_style_attention_shape_with_acr_and_text():
    q, k, v, ks, vs = _inputs()
    kt = torch.randn(2, 5, 8, generator=torch.Generator().manual_seed(1))
    vt = torch.randn(2, 5, 8, generator=torch.Generator().manual_seed(2))
    valid = torch.ones(5, dtype=torch.bool)
    cfg = StyleIDConfig(acr=True, q_chunk=4)
    out = _style_attention(q, q, k, v, ks, vs, cfg, kappa_q=4, kappa_s=4,
                           k_text=kt, v_text=vt, text_valid=valid)
    assert out.shape == q.shape
    assert torch.isfinite(out).all()


def test_position_free_channel_subset():
    q, k, v, ks, vs = _inputs()
    cfg = StyleIDConfig(acr=True, position_free_dims=4, q_chunk=4)
    out = _style_attention(q, q, k, v, ks, vs, cfg, kappa_q=4, kappa_s=4)
    assert out.shape == q.shape
    assert torch.isfinite(out).all()
