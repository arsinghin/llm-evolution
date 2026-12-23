"""Prove Phase A decode kernels match exact naive attention math in fp32."""

import math
import torch
import torch.nn.functional as F

from scripts.bench_inference import DecodeGQALayer, DecodeMLALayer


def test_mla_weight_absorption_exact_equivalence():
    """Absorbing W_uk into q_nope and W_uv into latent_out must match naive KV up-projection."""
    torch.manual_seed(42)
    bsz, ctx_len, d_model = 2, 16, 256
    layer = DecodeMLALayer(d_model=d_model, n_heads=8, d_c=64, d_nope=16, d_rope=16, d_v=32)
    layer.eval()

    c_kv_cache = torch.randn(bsz, ctx_len, 64)
    k_rope_cache = torch.randn(bsz, ctx_len, 16)
    x = torch.randn(bsz, 1, d_model)
    pos = ctx_len - 1

    with torch.no_grad():
        c_kv_abs = c_kv_cache.clone()
        k_rope_abs = k_rope_cache.clone()
        out_abs = layer.decode_step(x, (c_kv_abs, k_rope_abs), pos=pos)

        # Reference naive up-projection using the updated compressed caches
        q = layer.w_q(x).view(bsz, 1, layer.n_heads, layer.q_head_dim).transpose(1, 2)
        q_nope, q_rope = torch.split(q, [layer.d_nope, layer.d_rope], dim=-1)
        k_nope = layer.w_uk(c_kv_abs).view(bsz, ctx_len, layer.n_heads, layer.d_nope).transpose(1, 2)
        v = layer.w_uv(c_kv_abs).view(bsz, ctx_len, layer.n_heads, layer.d_v).transpose(1, 2)
        k_rope = k_rope_abs.unsqueeze(1).expand(-1, layer.n_heads, -1, -1)

        q_full = torch.cat([q_nope, q_rope], dim=-1)
        k_full = torch.cat([k_nope, k_rope], dim=-1)
        scores = torch.matmul(q_full, k_full.transpose(-2, -1)) / math.sqrt(layer.q_head_dim)
        attn = F.softmax(scores, dim=-1, dtype=torch.float32)
        out_naive = torch.matmul(attn, v)
        out_naive = layer.w_o(out_naive.transpose(1, 2).contiguous().view(bsz, 1, layer.n_heads * layer.d_v))

    max_diff = (out_abs - out_naive).abs().max().item()
    assert max_diff < 1e-5, f"MLA absorption mismatch: max diff {max_diff:.2e}"


def test_gqa_zero_copy_broadcast_exact_equivalence():
    """Zero-copy head-group broadcasting must match explicit repeat_interleave GQA."""
    torch.manual_seed(43)
    bsz, ctx_len, d_model = 2, 16, 256
    layer = DecodeGQALayer(d_model=d_model, n_heads=8, n_kv_heads=2)
    layer.eval()

    k_cache = torch.randn(bsz, 2, ctx_len, 32)
    v_cache = torch.randn(bsz, 2, ctx_len, 32)
    x = torch.randn(bsz, 1, d_model)
    pos = ctx_len - 1

    with torch.no_grad():
        k_bc = k_cache.clone()
        v_bc = v_cache.clone()
        out_bc = layer.decode_step(x, (k_bc, v_bc), pos=pos)

        q = layer.w_q(x).view(bsz, 1, layer.n_heads, layer.head_dim).transpose(1, 2)
        k_exp = k_bc.repeat_interleave(layer.n_rep, dim=1)
        v_exp = v_bc.repeat_interleave(layer.n_rep, dim=1)
        scores = torch.matmul(q, k_exp.transpose(-2, -1)) / math.sqrt(layer.head_dim)
        attn = F.softmax(scores, dim=-1, dtype=torch.float32)
        out_naive = torch.matmul(attn, v_exp)
        out_naive = layer.w_o(out_naive.transpose(1, 2).contiguous().view(bsz, 1, d_model))

    max_diff = (out_bc - out_naive).abs().max().item()
    assert max_diff < 1e-5, f"GQA broadcast mismatch: max diff {max_diff:.2e}"
