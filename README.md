# llm-evolution

[![CI](https://github.com/arsinghin/llm-evolution/actions/workflows/ci.yml/badge.svg)](https://github.com/arsinghin/llm-evolution/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-1C1C1C.svg)](LICENSE) [![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-2C4B6E.svg)](pyproject.toml) [![HF Checkpoints](https://img.shields.io/badge/HF%20Checkpoints-arsinghin%2Fllm--evolution-B8862D.svg)](https://huggingface.co/arsinghin/llm-evolution-checkpoints) [![Live Arena](https://img.shields.io/badge/Live%20Arena-HF%20Space-1E3A5F.svg)](https://huggingface.co/spaces/arsinghin/llm-evolution-arena)

**Nine years of LLM architecture, systems, and optimizer evolution (2017 → 2026) — implemented from scratch and rigorously ablated on a single Tesla T4 GPU.**

Every model shares the exact same frozen FineWeb-Edu 100M-token shard, 8,192-token BPE tokenizer, `seq_len=512`, ~13.2M active parameters/token budget, and apples-to-apples validation contract (`targets[:, 256:]`). Across **21 training runs (~1.65B tokens, 17.9 T4 GPU-hours)** and a **27-point silicon KV-cache sweep**, this repository isolates what actually moves validation bits-per-byte (`val_bpb`), VRAM, and throughput—and documents the real hardware traps encountered along the way.

> **Full technical paper with all tables, z-scores, and hardware diagnostics:** [`REPORT.md`](REPORT.md)
> **Transition-by-transition architecture & math guide:** [`docs/EVOLUTION_GUIDE.md`](docs/EVOLUTION_GUIDE.md) · **Live CLI inspector:** `uv run --extra cpu python scripts/model_summary.py`
> **End-to-end reproduction & sampling:** [`REPRODUCE.md`](REPRODUCE.md) · **Kaggle T4 Notebook:** [`notebooks/kaggle_t4_runner.ipynb`](notebooks/kaggle_t4_runner.ipynb)
> **Open `v7` Research Backlog:** [`docs/OPEN_QUESTIONS.md`](docs/OPEN_QUESTIONS.md) · **Build & Submit `v7`:** [`CONTRIBUTING.md`](CONTRIBUTING.md)

---

## Three Surprises From 1.65B Tokens

1. **896 parameters beat 17.5 million parameters:** Adding per-head `Q/K RMSNorm` (`v6a`, `+896` params) beat 30.75M DeepSeek Sparse MoE (`v5a`) at 50M tokens (`1.5269` vs. `1.5598 val_bpb`).
2. **Turning on `bfloat16` FlashAttention made T4 training slower and higher-VRAM:** PyTorch's `bf16` autocast on Turing (SM75) silently falls back to `fp32` Math SDPA (`6,506 MB`, `13.3k tok/s`). Switching to native `fp16` + `GradScaler` unlocked a **4.59× speedup** (`60.9k tok/s`) and **−62.9% VRAM** (`2,417 MB`).
3. **Sparse MoE lost at 50M tokens, then flipped and won at 100M+ tokens:** DeepSeek-V3 Mini (`v5c`, 30.75M total / 13.20M active) trailed dense `v4a` at 50M tokens (`+0.0062 bpb`), crossed over right at ~98M tokens, and beat `v4a` by **−1.41%** at 200M tokens—then compounded super-additively with QK-Norm + router-safe Muon (`v6c`, **`1.4355 val_bpb`**).

---

## Headline Results

![Tier-1 Evolution Ladder](docs/figures/01_tier1_evolution_ladder.png)

### Tier-1 Leaderboard (50M Tokens, Paired `seed=42`, Tesla T4)

| Model | Era / Key Innovation | Total (Active) Params | KV Cache | Precision | Best `val_bpb` | Speed (tok/s) | Peak VRAM |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `v1_2017_vaswani` | 2017 Post-LN Enc-Dec (`lr=6e-4, w=150`) | 13.16M | 1.0× | `bf16` | 2.7098 | 28,754 | 2,307 MB |
| `v1b_2017_vaswani_warmup500` | + Stabilized warmup (`lr=3e-4, w=500`) | 13.16M | 1.0× | `bf16` | 2.1560 | 29,799 | 2,307 MB |
| `v2_2019_gpt2` | 2019 GPT-2 Pre-LN Decoder + GELU | 13.29M | 1.0× | `bf16` | 1.7647 | 13,095 | 5,232 MB |
| `v3a_2021_rope` | 2021 + RoPE | 13.15M | 1.0× | `bf16` | 1.6803 | 12,239 | 5,231 MB |
| `v3b_2022_rmsnorm` | 2022 + Pure-Python RMSNorm | 13.15M | 1.0× | `bf16` | 1.6837 | 12,156 | 5,462 MB |
| `v3c_2023_swiglu` | 2023 + SwiGLU (`d_ff=688`) + bias-free | 13.17M | 1.0× | `bf16` | 1.5820 | 12,126 | 5,682 MB |
| `v4a_2024_flash_fused` | 2024 + SDPA & `nn.RMSNorm` (`bf16` fallback) | 13.17M | 1.0× | `bf16` | 1.5777 | 13,251 | 6,506 MB |
| `v4a_2024_flash_fused_fp16` | **Native T4 `fp16` + Memory-Efficient SDPA** | 13.17M | 1.0× | **`fp16`** | 1.5784 | **60,888** | **2,417 MB** |
| `v4b_2024_gqa` | 2024 + GQA (`8Q/2KV`) + `d_ff=816` | 13.17M | 4.0× | `bf16` | 1.5957 | 13,673 | 6,729 MB |
| `v5a_2025_moe` | 2025 + DeepSeek-V3 MoE on GQA (`1S+8R, top-2`) | 30.75M (13.20M) | 4.0× | `bf16` | 1.5598 | 10,760 | 7,716 MB |
| `v5b_2025_mla` | 2025 + DeepSeek MLA (`d_c=64, d_r=16`) | 13.17M | **6.4×** | `bf16` | 1.6078 | 12,639 | 6,787 MB |
| `v5c_2025_deepseek_v3_fp16` | 2025 DeepSeek-V3 Mini (MLA + MoE + Telemetry) | 30.75M (13.20M) | **6.4×** | **`fp16`** | 1.5846 | 32,774 | 3,576 MB |
| `v6a_2025_qknorm_fp16` | 2025 + Per-head Q/K RMSNorm (+896 params) | 13.17M | 1.0× | **`fp16`** | 1.5269 | 46,990 | 2,872 MB |
| `v6b_2026_muon_fp16` | 2026 + Muon (`lr=0.02`) + AuxAdam (`6e-4`) | 13.17M | 1.0× | **`fp16`** | 1.4554 | 43,709 | 2,830 MB |
| `v6c_2026_frontier_moe_fp16` | **2026 Capstone:** MLA + MoE + QK-Norm + Muon | 30.75M (13.20M) | **6.4×** | **`fp16`** | **1.4355** | 21,955 | 3,926 MB |

* **3-Seed Variance Floor (`v4a_fp16`, seeds `42 / 1337 / 2025`):** `1.5894 ± 0.0098 val_bpb` (`60,956.6 ± 62.3 tok/s`). Every major architectural/optimizer leap (`v2`, `v3a`, `v3c`, `v5a`, `v6a`, `v6b`) exceeds `3.6σ–71.7σ`.

### Tier-2 Chinchilla Validation (200M Tokens, ~15.2 tok/active-param, `fp16`)

![Tier-2 Chinchilla Crossover](docs/figures/03_tier2_chinchilla_crossover.png)

| Model | Params (Active) | Best `val_bpb` | Final `val_loss` | Speed (tok/s) | Peak VRAM | Runtime |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `t2_v2_2019_gpt2_fp16` | 13.29M (13.29M) | 1.3783 | 3.6992 | 29,330 | 5,232 MB | 113.6 min |
| `t2_v4a_2024_flash_fused_fp16` | 13.17M (13.17M) | 1.3363 | 3.5864 | **61,046** | **2,417 MB** | **54.6 min** |
| `t2_v5c_2025_deepseek_v3_fp16` | 30.75M (13.20M) | 1.3175 | 3.5359 | 33,019 | 3,581 MB | 100.9 min |
| `t2_v6b_2026_muon_fp16` | 13.17M (13.17M) | **1.2978** | **3.4832** | 45,582 | 2,830 MB | 73.1 min |

---

## Systems & Hardware Highlights

| Finding | Key Metric | Figure |
| :--- | :--- | :--- |
| **Turing `bf16` SDPA fallback vs native `fp16`** | **4.59×** faster (`60.9k tok/s`), **−62.9%** VRAM (`2,417 MB`) at `+0.0007 bpb` parity | [`05_systems_fp16_vs_bf16.png`](docs/figures/05_systems_fp16_vs_bf16.png) |
| **Real silicon KV-cache decode sweep** | Exact **4.00×** (GQA) & **6.40×** (MLA) GPU KV compression; MHA OOMs at `(256, 8192)`; documents eager cuBLAS broadcast copy tax | [`04_kv_cache_silicon_bench.png`](docs/figures/04_kv_cache_silicon_bench.png) |
| **Auxiliary-loss-free MoE routing** | `norm_H = 1.0000` across all 6,103 steps (200M tokens); steady-state expert load `12.41%–12.70%` (ideal `12.50%`) | [`06_moe_router_telemetry.png`](docs/figures/06_moe_router_telemetry.png) |

---

## Pretrained Checkpoints (Hugging Face Hub)

Compact `fp16` inference weights and the shared 8,192-vocab BPE tokenizer are hosted at [`arsinghin/llm-evolution-checkpoints`](https://huggingface.co/arsinghin/llm-evolution-checkpoints).

| Checkpoint File | Architecture | Budget | Best `val_bpb` | Size |
| :--- | :--- | :---: | :---: | :---: |
| `v2_2019_gpt2_fp16.safetensors` | `v2_2019_gpt2` (2019 GPT-2 baseline) | 50M | 1.7648 | 26.7 MB |
| `v6c_2026_frontier_moe_fp16.safetensors` | `v6c_2026_deepseek_qknorm` (MLA + MoE + QK-Norm + Muon) | 50M | 1.4355 | 61.8 MB |
| `t2_v6b_2026_muon_fp16.safetensors` | `v6a_2025_qknorm` (Dense QK-Norm + Muon) | 200M | **1.2978** | 26.5 MB |

Sample directly from Hugging Face Hub on CPU (auto-downloads weights and `tokenizer.json`):

```bash
uv run --extra cpu --with huggingface_hub --with safetensors --with tokenizers python scripts/sample.py \
  --model v6a_2025_qknorm \
  --hf-repo arsinghin/llm-evolution-checkpoints \
  --hf-file t2_v6b_2026_muon_fp16.safetensors \
  --prompt "In modern neural networks, attention mechanisms" \
  --max-new-tokens 80 --temperature 0.8 --top-k 40 --seed 42

```

**Unedited Side-by-Side Completions** *(Prompt: `"In modern neural networks, attention mechanisms"`, `temp=0.8, top_k=40, seed=42`)*:

* **2019 GPT-2 (`v2`, 50M, `1.7648 bpb`):** *"In modern neural networks, attention mechanisms and environmental processes. The data has been used for the current data and, in which these technologies are designed to be a small percentage of data... The data of the data has a new and a lot of information."*
* **2026 Frontier MoE (`v6c`, 50M, `1.4355 bpb`):** *"In modern neural networks, attention mechanisms may be used as well. However, research has shown that a number of factors include: - A range of factors... - Critical factors of the developmental conditions of the disease."*
* **2026 Dense Muon (`t2_v6b`, 200M, `1.2978 bpb`):** *"In modern neural networks, attention mechanisms are often referred to as a neural network. The study also examined how the neural networks influence cognitive function (i.e., brain ability), and the neural network in the brain that control cognitive function..."*

---

## Mechanistic Diagnostics (`v2` vs. `v6c` vs. `t2_v6b`)

Running `scripts/diagnose.py` on the hosted SafeTensors checkpoints shows *why* QK-Norm + Muon dominate: unnormalized 2019 GPT-2 (`v2`) spikes to **`Peak |Q·Kᵀ / √d| = 100.13`** with diffuse average attention (`Mean H = 0.7535`), whereas QK-Norm bounds `v6c` to **`10.94` (9.2× lower)** and `t2_v6b` to **`16.20` (6.2× lower)** with sharper attention (`Mean H = 0.5736`).

![Mechanistic Diagnostics](docs/figures/07_mechanistic_diagnostics.png)

```bash
uv run --extra cpu --extra viz --with huggingface_hub --with safetensors --with tokenizers   python scripts/diagnose.py
```

---

## Repository Structure

```text
llm-evolution/
├── harness/
│   ├── train.py                  # Unified training/eval harness (--dtype, --optimizer, router telemetry)
│   └── muon.py                   # Newton-Schulz Muon + AuxAdam hybrid optimizer
├── models/
│   ├── v1_2017_vaswani/          # 2017 Post-LN Encoder-Decoder
│   ├── v2_2019_gpt2/             # 2019 Pre-LN Causal Decoder + GELU
│   ├── v3a_2021_rope/            # 2021 + Rotary Position Embeddings
│   ├── v3b_2022_rmsnorm/         # 2022 + Pure-Python RMSNorm
│   ├── v3c_2023_swiglu/          # 2023 + SwiGLU & bias-free projections
│   ├── v4a_2024_flash_fused/     # 2024 + PyTorch SDPA & native nn.RMSNorm
│   ├── v4b_2024_gqa/             # 2024 + Grouped-Query Attention (8Q/2KV)
│   ├── v5a_2025_moe/             # 2025 + DeepSeek-V3 Fine-Grained Sparse MoE
│   ├── v5b_2025_mla/             # 2025 + DeepSeek Multi-Head Latent Attention
│   ├── v5c_2025_deepseek_v3/     # 2025 Capstone: MLA + Sparse MoE + Router Telemetry
│   ├── v6a_2025_qknorm/          # 2025–2026 + Per-head Q/K RMSNorm (used with AdamW & Muon)
│   └── v6c_2026_deepseek_qknorm/ # 2026 Capstone: MLA + Sparse MoE + QK-Norm (router-safe Muon)
├── scripts/
│   ├── bench_inference.py        # Silicon KV-cache & single-token decode benchmark
│   └── plot_results.py           # Reproduces all 6 light-mode PNG+SVG figures from raw logs
├── results/                      # Raw leaderboard CSVs, inference sweep CSV, and per-run JSONL logs
├── docs/figures/                 # 6 publication figures (300 DPI PNG + vector SVG)
├── REPORT.md                     # Full technical report
└── README.md

```

---

## Quick Reproduction

```bash
# 1. Train the 2026 frontier champion (QK-Norm + Muon) on a GPU (~19 min on T4 for 50M tokens)
python harness/train.py \
  --model v6a_2025_qknorm \
  --run-name v6b_2026_muon_fp16 \
  --dtype fp16 \
  --optimizer muon \
  --muon-lr 0.02 \
  --data-dir data/frozen_fineweb_edu_100m \
  --budget-tokens 50000000 \
  --micro-batch-size 16 \
  --grad-accum-steps 4

# 2. Run the real silicon KV-cache & decode sweep (MHA vs GQA vs MLA, ~5 min on T4)
python scripts/bench_inference.py --out-csv results/inference_kv_bench.csv

# 3. Regenerate all 6 figures from raw CSV/JSONL logs
uv run --no-project --with matplotlib --with pandas --with numpy python scripts/plot_results.py

```

