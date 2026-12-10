import argparse
import csv
import gc
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F


class DecodeMHALayer(nn.Module):
    """v4a (8Q / 8KV) single-token autoregressive decode attention."""

    def __init__(self, d_model: int = 256, n_heads: int = 8):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)

    def alloc_cache(self, bsz: int, ctx_len: int, device, dtype):
        k = torch.empty((bsz, self.n_heads, ctx_len, self.head_dim), device=device, dtype=dtype)
        v = torch.empty((bsz, self.n_heads, ctx_len, self.head_dim), device=device, dtype=dtype)
        return k, v

    def decode_step(self, x: torch.Tensor, cache, pos: int) -> torch.Tensor:
        bsz, _, d_model = x.size()
        k_cache, v_cache = cache

        q = self.w_q(x).view(bsz, 1, self.n_heads, self.head_dim).transpose(1, 2)
        k_new = self.w_k(x).view(bsz, 1, self.n_heads, self.head_dim).transpose(1, 2)
        v_new = self.w_v(x).view(bsz, 1, self.n_heads, self.head_dim).transpose(1, 2)

        k_cache[:, :, pos : pos + 1, :] = k_new
        v_cache[:, :, pos : pos + 1, :] = v_new

        scores = torch.matmul(q, k_cache.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = F.softmax(scores, dim=-1, dtype=torch.float32).to(x.dtype)
        out = torch.matmul(attn, v_cache)
        out = out.transpose(1, 2).contiguous().view(bsz, 1, d_model)
        return self.w_o(out)


class DecodeGQALayer(nn.Module):
    """v4b (8Q / 2KV) zero-copy head-group broadcast decode attention."""

    def __init__(self, d_model: int = 256, n_heads: int = 8, n_kv_heads: int = 2):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_rep = n_heads // n_kv_heads
        self.head_dim = d_model // n_heads
        self.w_q = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.w_k = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.w_v = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)

    def alloc_cache(self, bsz: int, ctx_len: int, device, dtype):
        k = torch.empty((bsz, self.n_kv_heads, ctx_len, self.head_dim), device=device, dtype=dtype)
        v = torch.empty((bsz, self.n_kv_heads, ctx_len, self.head_dim), device=device, dtype=dtype)
        return k, v

    def decode_step(self, x: torch.Tensor, cache, pos: int) -> torch.Tensor:
        bsz, _, d_model = x.size()
        k_cache, v_cache = cache

        q = self.w_q(x).view(bsz, self.n_kv_heads, self.n_rep, 1, self.head_dim)
        k_new = self.w_k(x).view(bsz, 1, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v_new = self.w_v(x).view(bsz, 1, self.n_kv_heads, self.head_dim).transpose(1, 2)

        k_cache[:, :, pos : pos + 1, :] = k_new
        v_cache[:, :, pos : pos + 1, :] = v_new

        # Zero-copy broadcast across n_rep query heads per KV group
        scores = torch.matmul(q, k_cache.unsqueeze(2).transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = F.softmax(scores, dim=-1, dtype=torch.float32).to(x.dtype)
        out = torch.matmul(attn, v_cache.unsqueeze(2))
        out = out.view(bsz, self.n_heads, 1, self.head_dim).transpose(1, 2).contiguous().view(bsz, 1, d_model)
        return self.w_o(out)


class DecodeMLALayer(nn.Module):
    """
    v5b (DeepSeek MLA) decode attention with Weight Absorption:
    - Caches only c_kv (d_c=64) + k_rope (d_rope=16) = 80 floats/token/layer.
    - Absorbs W_uk into q_nope and W_uv into the post-attention latent output,
      so c_kv is never expanded across context_len in VRAM.
    """

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 8,
        d_c: int = 64,
        d_nope: int = 16,
        d_rope: int = 16,
        d_v: int = 32,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.d_c = d_c
        self.d_nope = d_nope
        self.d_rope = d_rope
        self.d_v = d_v
        self.q_head_dim = d_nope + d_rope

        self.w_q = nn.Linear(d_model, n_heads * self.q_head_dim, bias=False)
        self.w_dkv = nn.Linear(d_model, d_c, bias=False)
        self.norm_kv = nn.RMSNorm(d_c, eps=1e-6)
        self.w_uk = nn.Linear(d_c, n_heads * d_nope, bias=False)
        self.w_uv = nn.Linear(d_c, n_heads * d_v, bias=False)
        self.w_kr = nn.Linear(d_model, d_rope, bias=False)
        self.w_o = nn.Linear(n_heads * d_v, d_model, bias=False)

    def alloc_cache(self, bsz: int, ctx_len: int, device, dtype):
        c_kv = torch.empty((bsz, ctx_len, self.d_c), device=device, dtype=dtype)
        k_rope = torch.empty((bsz, ctx_len, self.d_rope), device=device, dtype=dtype)
        return c_kv, k_rope

    def decode_step(self, x: torch.Tensor, cache, pos: int) -> torch.Tensor:
        bsz, _, _ = x.size()
        c_kv_cache, k_rope_cache = cache

        q = self.w_q(x).view(bsz, 1, self.n_heads, self.q_head_dim).transpose(1, 2)
        q_nope, q_rope = torch.split(q, [self.d_nope, self.d_rope], dim=-1)

        # Compress and cache only the single new token's latent + shared RoPE key
        c_kv_new = self.norm_kv(self.w_dkv(x))  # (B, 1, d_c)
        k_rope_new = self.w_kr(x)               # (B, 1, d_rope)
        c_kv_cache[:, pos : pos + 1, :] = c_kv_new
        k_rope_cache[:, pos : pos + 1, :] = k_rope_new

        # Weight absorption for K: project single-token q_nope into d_c latent space
        # w_uk.weight shape: (n_heads * d_nope, d_c) -> (n_heads, d_nope, d_c)
        w_uk_h = self.w_uk.weight.view(self.n_heads, self.d_nope, self.d_c)
        q_absorbed = torch.einsum("bhqd,hdc->bhqc", q_nope, w_uk_h)  # (B, H, 1, d_c)

        # Compute attention scores directly against compressed caches
        scores_nope = torch.matmul(q_absorbed, c_kv_cache.unsqueeze(1).transpose(-2, -1))
        scores_rope = torch.matmul(q_rope, k_rope_cache.unsqueeze(1).transpose(-2, -1))
        scores = (scores_nope + scores_rope) / math.sqrt(self.q_head_dim)

        attn = F.softmax(scores, dim=-1, dtype=torch.float32).to(x.dtype)  # (B, H, 1, T)

        # Weighted sum in compact latent space (B, H, 1, d_c), then absorb W_uv
        latent_out = torch.matmul(attn, c_kv_cache.unsqueeze(1))
        w_uv_h = self.w_uv.weight.view(self.n_heads, self.d_v, self.d_c)
        out = torch.einsum("bhqc,hvc->bhqv", latent_out, w_uv_h)  # (B, H, 1, d_v)

        out = out.transpose(1, 2).contiguous().view(bsz, 1, self.n_heads * self.d_v)
        return self.w_o(out)


class DecodeStack(nn.Module):
    """14-layer attention-only decode stack for isolating KV-cache VRAM & decode latency."""

    def __init__(self, arch: str, n_layers: int = 14, d_model: int = 256):
        super().__init__()
        self.arch = arch
        self.d_model = d_model
        if arch == "v4a_mha":
            self.layers = nn.ModuleList([DecodeMHALayer(d_model, 8) for _ in range(n_layers)])
            self.kv_floats_per_tok_layer = 2 * 8 * 32  # 512
        elif arch == "v4b_gqa":
            self.layers = nn.ModuleList([DecodeGQALayer(d_model, 8, 2) for _ in range(n_layers)])
            self.kv_floats_per_tok_layer = 2 * 2 * 32  # 128
        elif arch == "v5b_mla":
            self.layers = nn.ModuleList([DecodeMLALayer(d_model, 8, 64, 16, 16, 32) for _ in range(n_layers)])
            self.kv_floats_per_tok_layer = 64 + 16     # 80
        else:
            raise ValueError(f"Unknown arch: {arch}")

    def alloc_caches(self, bsz: int, ctx_len: int, device, dtype):
        return [layer.alloc_cache(bsz, ctx_len, device, dtype) for layer in self.layers]

    def decode_step(self, x: torch.Tensor, caches, pos: int) -> torch.Tensor:
        for layer, cache in zip(self.layers, caches):
            x = x + layer.decode_step(x, cache, pos)
        return x


def benchmark_one(
    arch: str,
    bsz: int,
    ctx_len: int,
    warmup_steps: int,
    bench_steps: int,
    device: torch.device,
    dtype: torch.dtype,
) -> dict:
    n_layers = 14
    bytes_per_elem = 2 if dtype in (torch.float16, torch.bfloat16) else 4
    model = DecodeStack(arch=arch, n_layers=n_layers, d_model=256).to(device=device, dtype=dtype)
    model.eval()

    theoretical_kv_mb = (
        bsz * ctx_len * n_layers * model.kv_floats_per_tok_layer * bytes_per_elem
    ) / (1024 ** 2)

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        mem_before_cache = torch.cuda.memory_allocated(device)
    else:
        mem_before_cache = 0

    try:
        with torch.no_grad():
            caches = model.alloc_caches(bsz, ctx_len, device, dtype)
            # Fill caches with non-zero values to ensure physical memory backing
            for c0, c1 in caches:
                c0.zero_()
                c1.zero_()

            if device.type == "cuda":
                torch.cuda.synchronize(device)
                actual_kv_mb = (torch.cuda.memory_allocated(device) - mem_before_cache) / (1024 ** 2)
            else:
                actual_kv_mb = theoretical_kv_mb

            x = torch.randn((bsz, 1, 256), device=device, dtype=dtype)

            # Warmup
            for i in range(warmup_steps):
                _ = model.decode_step(x, caches, pos=ctx_len - 1)
            if device.type == "cuda":
                torch.cuda.synchronize(device)

            # Timed decode steps
            t0 = time.perf_counter()
            for i in range(bench_steps):
                _ = model.decode_step(x, caches, pos=ctx_len - 1)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            dt = time.perf_counter() - t0

            ms_per_step = (dt / bench_steps) * 1000.0
            decode_tok_s = (bsz * bench_steps) / max(dt, 1e-9)
            peak_vram_mb = (
                torch.cuda.max_memory_allocated(device) / (1024 ** 2)
                if device.type == "cuda"
                else 0.0
            )
            status = "OK"

    except torch.cuda.OutOfMemoryError:
        status = "OOM"
        actual_kv_mb = -1.0
        peak_vram_mb = -1.0
        ms_per_step = -1.0
        decode_tok_s = -1.0
    finally:
        if "caches" in locals():
            del caches
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return {
        "arch": arch,
        "batch_size": bsz,
        "ctx_len": ctx_len,
        "status": status,
        "theoretical_kv_mb": round(theoretical_kv_mb, 2),
        "actual_kv_mb": round(actual_kv_mb, 2),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "ms_per_step": round(ms_per_step, 3),
        "decode_tok_s": round(decode_tok_s, 1),
        "dtype": str(dtype).replace("torch.", ""),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
    }


def main():
    p = argparse.ArgumentParser(description="Real silicon KV-cache & decode benchmark (MHA vs GQA vs MLA)")
    p.add_argument("--out-csv", type=str, default="results/inference_kv_bench.csv")
    p.add_argument("--smoke", action="store_true", help="Fast CPU/GPU sanity sweep")
    p.add_argument("--warmup-steps", type=int, default=5)
    p.add_argument("--bench-steps", type=int, default=20)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    if args.smoke:
        grid = [(1, 128), (4, 256)]
        warmup_steps, bench_steps = 1, 3
    else:
        # Sweeps from single-user to high-throughput serving where MHA OOMs, then GQA OOMs, and MLA survives
        grid = [
            (1, 512),
            (1, 4096),
            (16, 4096),
            (64, 4096),
            (64, 8192),
            (128, 4096),
            (128, 8192),
            (256, 8192),
            (256, 16384),
        ]
        warmup_steps, bench_steps = args.warmup_steps, args.bench_steps

    archs = ["v4a_mha", "v4b_gqa", "v5b_mla"]
    rows = []

    print(f"Device: {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'} | Dtype: {dtype}")
    print(f"{'Arch':<10} {'Bsz':>4} {'Ctx':>6} | {'Status':<4} | {'KV MB':>8} {'Peak MB':>8} | {'ms/step':>8} {'tok/s':>10}")
    print("-" * 74)

    for bsz, ctx_len in grid:
        for arch in archs:
            row = benchmark_one(arch, bsz, ctx_len, warmup_steps, bench_steps, device, dtype)
            rows.append(row)
            if row["status"] == "OK":
                print(
                    f"{arch:<10} {bsz:4d} {ctx_len:6d} | {'OK':<4} | "
                    f"{row['actual_kv_mb']:8.1f} {row['peak_vram_mb']:8.1f} | "
                    f"{row['ms_per_step']:8.2f} {row['decode_tok_s']:10.1f}"
                )
            else:
                print(
                    f"{arch:<10} {bsz:4d} {ctx_len:6d} | {'OOM':<4} | "
                    f"{row['theoretical_kv_mb']:8.1f}* {'OOM':>8} | {'-':>8} {'-':>10}"
                )

    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    with open(args.out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved benchmark results to {args.out_csv}")


if __name__ == "__main__":
    main()
