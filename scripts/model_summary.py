"""Zero-GPU architecture inspector across all 11 evolutionary Transformer models.

Dynamically instantiates every model in models/*/model.py and computes:
  - Exact total parameters (deduplicated for weight tying)
  - Exact active parameters per token (scaling routed MoE experts by top_k / n_routed)
  - Analytical forward MFLOPs / input token at seq_len=512 (linear matmuls + attention)
  - KV-cache floats per token per layer, compression vs MHA, and fp16 MB at (B=64, Ctx=4096)
"""

import argparse
import importlib
import json
import sys
from pathlib import Path

import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MODELS = [
    ("v1_2017_vaswani", "2017 Post-LN Enc-Dec (6E+6D), Sinusoidal"),
    ("v2_2019_gpt2", "2019 Pre-LN Decoder (14L), Learned Pos, GELU"),
    ("v3a_2021_rope", "2021 +RoPE (drops learned pos_emb)"),
    ("v3b_2022_rmsnorm", "2022 +RMSNorm (pure Python)"),
    ("v3c_2023_swiglu", "2023 +SwiGLU (d_ff=688), bias-free"),
    ("v4a_2024_flash_fused", "2024 +PyTorch SDPA & native nn.RMSNorm"),
    ("v4b_2024_gqa", "2024 +GQA (8Q/2KV), SwiGLU d_ff=816"),
    ("v5a_2025_moe", "2025 +DeepSeek MoE (1S+8R, top-2) on GQA"),
    ("v5b_2025_mla", "2025 +DeepSeek MLA (d_c=64, d_r=16)"),
    ("v5c_2025_deepseek_v3", "2025 DeepSeek-V3 Mini (MLA + Sparse MoE)"),
    ("v6a_2025_qknorm", "2025-26 +Per-head Q/K RMSNorm (AdamW / Muon)"),
    ("v6c_2026_deepseek_qknorm", "2026 Capstone: MLA + Sparse MoE + QK-Norm (Muon)"),
]


def _find_moe_ratio(model: nn.Module) -> float:
    for m in model.modules():
        if hasattr(m, "n_routed") and hasattr(m, "top_k") and hasattr(m, "experts"):
            return float(m.top_k) / float(m.n_routed)
    return 1.0


def _detect_kv_spec(model: nn.Module, model_name: str) -> tuple[int, int, str]:
    """Return (kv_floats_per_tok_per_layer, n_kv_layers, attn_kind)."""
    if model_name == "v1_2017_vaswani":
        # 6 decoder layers (self-attn K,V) + 6 encoder states (cross-attn K,V) -> 512 floats/tok/layer across 12 layers
        return 512, 12, "MHA (Enc-Dec)"

    n_layers = getattr(model, "n_layers", 14)
    for m in model.modules():
        if hasattr(m, "d_c") and hasattr(m, "d_rope") and hasattr(m, "w_dkv"):
            return int(m.d_c + m.d_rope), n_layers, f"MLA (d_c={m.d_c}, d_r={m.d_rope})"
        if hasattr(m, "n_kv_heads") and hasattr(m, "head_dim"):
            return 2 * int(m.n_kv_heads) * int(m.head_dim), n_layers, f"GQA ({m.n_heads}Q/{m.n_kv_heads}KV)"
        if hasattr(m, "n_heads") and (hasattr(m, "head_dim") or hasattr(m, "d_k")):
            hd = int(getattr(m, "head_dim", None) or getattr(m, "d_k"))
            return 2 * int(m.n_heads) * hd, n_layers, f"MHA ({m.n_heads}Q/{m.n_heads}KV)"

    return 512, n_layers, "MHA"


def inspect_model(model_name: str, summary: str, vocab_size: int = 8192, seq_len: int = 512) -> dict:
    mod = importlib.import_module(f"models.{model_name}.model")
    model = mod.build_model(vocab_size=vocab_size, seq_len=seq_len)

    moe_ratio = _find_moe_ratio(model)

    # Exact unique total & active parameter counts
    total_params = 0
    active_params = 0.0
    seen: set[int] = set()
    for pname, p in model.named_parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        n = p.numel()
        total_params += n
        if ".experts." in pname:
            active_params += n * moe_ratio
        else:
            active_params += n

    # Exact analytical forward linear matmul FLOPs per input token (2 * in * out per nn.Linear)
    # For v1 (Enc-Dec), encoder layers, decoder layers, and lm_head each run on seq_len/2 tokens per window.
    linear_flops_per_tok = 0.0
    window_scale = 0.5 if model_name == "v1_2017_vaswani" else 1.0
    for mname, m in model.named_modules():
        if isinstance(m, nn.Linear):
            flops = 2.0 * m.in_features * m.out_features * window_scale
            if ".experts." in mname:
                flops *= moe_ratio
            linear_flops_per_tok += flops

    # Analytical attention QK^T + AV FLOPs per input token at seq_len
    d_model = 256
    if model_name == "v1_2017_vaswani":
        half = seq_len // 2
        # 6 enc full self-attn (4*T^2*d) + 6 dec causal self-attn (2*T^2*d) + 6 dec cross-attn (4*T^2*d), averaged over seq_len
        attn_flops_per_tok = (6 * 4 + 6 * 2 + 6 * 4) * (half ** 2) * d_model / seq_len
    else:
        n_layers = getattr(model, "n_layers", 14)
        # Causal self-attention: avg T/2 keys/query -> 2*(T/2)*d_qk + 2*(T/2)*d_v = T*(d_qk + d_v) = 2*T*d_model
        attn_flops_per_tok = n_layers * 2.0 * seq_len * d_model

    kv_floats, n_kv_layers, attn_kind = _detect_kv_spec(model, model_name)
    kv_compression = 512.0 / kv_floats
    # Serving KV cache at B=64, Ctx=4096 in fp16 (2 bytes/elem)
    kv_b64_4k_mb = (64 * 4096 * n_kv_layers * kv_floats * 2) / (1024 ** 2)

    return {
        "model": model_name,
        "attn": attn_kind,
        "total_params": total_params,
        "active_params": int(round(active_params)),
        "kv_floats_per_tok_layer": kv_floats,
        "kv_compression_vs_mha": round(kv_compression, 2),
        "kv_b64_4k_fp16_mb": round(kv_b64_4k_mb, 1),
        "fwd_mflops_per_tok_seq512": round((linear_flops_per_tok + attn_flops_per_tok) / 1e6, 2),
        "summary": summary,
    }


def main():
    p = argparse.ArgumentParser(description="Inspect all 11 llm-evolution architectures on CPU.")
    p.add_argument("--format", choices=["table", "markdown", "json"], default="table")
    p.add_argument("--seq-len", type=int, default=512)
    args = p.parse_args()

    rows = [inspect_model(name, desc, seq_len=args.seq_len) for name, desc in MODELS]

    if args.format == "json":
        print(json.dumps(rows, indent=2))
        return

    if args.format == "markdown":
        print("| Model | Attention | Total Params | Active Params | KV Floats/Tok/L | KV Comp. | KV @ B64·4K (fp16) | Fwd MFLOPs/Tok |")
        print("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for r in rows:
            print(
                f"| `{r['model']}` | {r['attn']} | {r['total_params']:,} | {r['active_params']:,} | "
                f"{r['kv_floats_per_tok_layer']} | {r['kv_compression_vs_mha']:.1f}× | "
                f"{r['kv_b64_4k_fp16_mb']:.0f} MB | {r['fwd_mflops_per_tok_seq512']:.2f} |"
            )
        return

    header = (
        f"{'Model':<24} {'Attention':<20} {'Total':>10} {'Active':>10} "
        f"{'KV/L':>5} {'Comp':>5} {'B64·4K':>8} {'MFLOPs/t':>9}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r['model']:<24} {r['attn']:<20} {r['total_params']:10,d} {r['active_params']:10,d} "
            f"{r['kv_floats_per_tok_layer']:5d} {r['kv_compression_vs_mha']:4.1f}x "
            f"{r['kv_b64_4k_fp16_mb']:6.0f}MB {r['fwd_mflops_per_tok_seq512']:9.2f}"
        )


if __name__ == "__main__":
    main()
