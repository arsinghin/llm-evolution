# From Vaswani (2017) to Muon (2026): A Controlled Empirical Study of Nine Years of LLM Architecture, Systems, and Optimizer Evolution

**Author:** AR Singh (`@arsinghin`)  
**Hardware:** Single NVIDIA Tesla T4 (Turing, SM75, 15 GB VRAM)  
**Scale:** 21 training runs · 1.65B total tokens processed (`1,649,442,816`) · ~17.9 GPU-hours + 27-point silicon inference sweep  

---

## 1. Executive Summary

Most LLM architecture tutorials compare models across different tokenizers, datasets, parameter counts, and training budgets. This study eliminates those confounders by implementing and ablating nine years of Transformer breakthroughs—from the 2017 Vaswani Encoder-Decoder (`v1`) through GPT-2 (`v2`), LLaMA-1 (`v3a`–`v3c`), Llama 3 / Mistral (`v4a`–`v4b`), DeepSeek-V3 (`v5a`–`v5c`), Qwen 3 / Gemma 2 QK-Norm (`v6a`), and Newton-Schulz orthogonalized Muon (`v6b`)—inside a single frozen harness on a single Tesla T4 GPU.

**Headline findings:**

1. **−32.50% `val_bpb` (71.7σ) at constant ~13.2M parameters (Tier-1, 50M tokens):** Moving from stabilized 2017 Vaswani (`v1b`: `2.1560`) to 2026 QK-Norm + Muon (`v6b`: `1.4554`) cuts validation loss by **−1.8802 nats** without adding active parameters—and **−46.29% (128.4σ)** from the unstabilized 2017 baseline (`v1`: `2.7098`).
2. **Tier-2 Chinchilla Validation (200M tokens, ~15.2 tok/active-param) catches a real scaling flip:** At 50M tokens (~1.6 tok/total-param), 30.75M DeepSeek-V3 Mini (`v5c`: MLA + MoE) trails dense `v4a` by `+0.0062 bpb`. At 200M tokens (~6.5 tok/total-param), **`v5c` flips and beats `v4a` by `−0.0188 bpb` (`−1.41%`)**, crossing over right at the ~98M-token mark. Meanwhile, 13.17M dense **`v6b` (QK-Norm + Muon)** breaks the `1.30` barrier at **`1.2978 val_bpb`**, outperforming 2019 GPT-2 (`1.3783`) by **−5.84%** and beating `v2`'s 200M-token quality in **34.4% fewer tokens** and **2.37× less wall-clock time**.
3. **Hardware-precision traps matter as much as architecture:** PyTorch's `bfloat16` autocast on Turing (SM75) silently falls back to an `fp32` Math SDPA backend, causing `v4a` to use *more* VRAM than explicit attention (`6,506 MB` vs `5,682 MB`). Switching to native **`--dtype fp16` + `GradScaler`** unlocks T4 Tensor Cores and Memory-Efficient SDPA for a **4.59× speedup** (`13.3k → 60.9k tok/s`) and **2.69× lower VRAM** (`6,506 → 2,417 MB`, `−62.9%`) at `+0.0007 bpb` numerical parity.
4. **Silicon KV-cache compression is exact—until eager cuBLAS broadcasting interferes:** Single-token autoregressive decode benchmarks on T4 verify exact **4.00×** (GQA) and **6.40×** (MLA with weight absorption) GPU KV-cache reductions, with MHA hitting OOM at `(batch=256, ctx=8192)` while GQA and MLA keep serving. At `(256, 16384)`, eager PyTorch's `torch.matmul` broadcasting materializes a `4.0 GB` contiguous copy in HBM—empirically demonstrating *why* production engines require fused SRAM kernels like FlashMLA and FlashDecoding.
5. **Auxiliary-loss-free MoE routing achieves exact uniform balance:** Across all 6,103 steps (200M tokens) of `t2_v5c_2025_deepseek_v3_fp16`, DeepSeek-V3's online `expert_bias` controller held normalized routing entropy locked at **`norm_H = 1.0000`**, keeping steady-state per-layer expert loads inside **`12.41%–12.70%`** (ideal `12.50%`) without any auxiliary loss term.

---

## 2. Experimental Protocol & Controls

| Control Axis | Specification |
| :--- | :--- |
| **Dataset** | Frozen FineWeb-Edu 100M-token shard (`data/frozen_fineweb_edu_100m`), single shared 8,192-token BPE tokenizer |
| **Sequence & Batch** | `seq_len = 512`, `micro_batch_size = 16`, `grad_accum_steps = 4` → **32,768 tokens/step** |
| **Budgets** | **Tier-1:** `49,971,200` tokens (1,525 steps, ~3.8 tok/active-param) · **Tier-2:** `199,983,104` tokens (6,103 steps, ~15.2 tok/active-param) |
| **Parameter Matching** | All dense models matched to **13.15M–13.29M** (`±1.0%`). Sparse MoE models (`v5a`, `v5c`) matched to **13.20M active params/token** (`+0.22%`) with **30.75M total params** (2.33× capacity). |
| **Apples-to-Apples Eval** | Every model—whether Encoder-Decoder (`v1`) or Decoder-Only (`v2`–`v6`)—is evaluated strictly on `targets[:, 256:]` over the exact same frozen validation batches. Across all runs, `val_loss / val_bpb = 2.68387` (constant validation bytes/token). |
| **Default Schedule** | AdamW (`β₁=0.9, β₂=0.95, wd=0.1` on 2D+ weights only), cosine decay `6e-4 → 6e-5`, 150-step linear warmup, grad clip `1.0`, paired `seed=42`. |

---

## 3. Tier-1 Architectural & Optimizer Ladder (50M Tokens)

![Tier-1 Evolution Ladder](docs/figures/01_tier1_evolution_ladder.png)

| Run | Era / Change Isolated | Total (Active) Params | KV Floats / Tok / Layer | Precision | Best `val_bpb` | Final `val_loss` | Speed (tok/s) | Peak VRAM (MB) | Runtime (min) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v1_2017_vaswani` | 2017 Post-LN Enc-Dec (`lr=6e-4, w=150`) | 13.16M | 512 (1.0×) | `bf16` | 2.7098 | 7.2727 | 28,754.3 | 2,307.0 | 29.0 |
| `v1b_2017_vaswani_warmup500` | + Stabilized warmup (`lr=3e-4, w=500`) | 13.16M | 512 (1.0×) | `bf16` | 2.1560 | 5.7864 | 29,799.3 | 2,307.0 | 27.9 |
| `v2_2019_gpt2` | 2019 GPT-2 Pre-LN Decoder, GELU, learned pos | 13.29M | 512 (1.0×) | `bf16` | 1.7647 | 4.7361 | 13,095.3 | 5,232.4 | 63.6 |
| `v3a_2021_rope` | 2021 + RoPE (drops learned `pos_emb`) | 13.15M | 512 (1.0×) | `bf16` | 1.6803 | 4.5097 | 12,238.5 | 5,231.4 | 68.1 |
| `v3b_2022_rmsnorm` | 2022 + Pure-Python RMSNorm | 13.15M | 512 (1.0×) | `bf16` | 1.6837 | 4.5189 | 12,155.6 | 5,462.4 | 68.5 |
| `v3c_2023_swiglu` | 2023 + SwiGLU (`d_ff=688`) + bias-free | 13.17M | 512 (1.0×) | `bf16` | 1.5820 | 4.2458 | 12,126.4 | 5,681.9 | 68.7 |
| `v4a_2024_flash_fused` | 2024 + SDPA & `nn.RMSNorm` (`bf16` fallback) | 13.17M | 512 (1.0×) | `bf16` | 1.5777 | 4.2345 | 13,251.3 | 6,506.4 | 62.9 |
| `v4a_2024_flash_fused_fp16` | **Phase B:** Native T4 `fp16` + Memory-Eff SDPA | 13.17M | 512 (1.0×) | **`fp16`** | 1.5784 | 4.2362 | **60,887.5** | **2,416.6** | **13.7** |
| `v4b_2024_gqa` | 2024 + GQA (`8Q/2KV`) + `d_ff=816` | 13.17M | 128 (4.0×) | `bf16` | 1.5957 | 4.2828 | 13,673.2 | 6,728.6 | 60.9 |
| `v5a_2025_moe` | 2025 + DeepSeek-V3 MoE on GQA (`1S+8R, top-2`) | 30.75M (13.20M) | 128 (4.0×) | `bf16` | 1.5598 | 4.1862 | 10,760.3 | 7,715.8 | 77.4 |
| `v5b_2025_mla` | 2025 + DeepSeek MLA (`d_c=64, d_r=16`, `d_ff=800`) | 13.17M | **80 (6.4×)** | `bf16` | 1.6078 | 4.3151 | 12,638.9 | 6,787.3 | 65.9 |
| `v5c_2025_deepseek_v3_fp16` | **Phase C:** DeepSeek-V3 Mini (MLA + MoE) | 30.75M (13.20M) | **80 (6.4×)** | **`fp16`** | 1.5846 | 4.2528 | 32,773.7 | 3,575.9 | 25.4 |
| `v6a_2025_qknorm_fp16` | **Phase E:** + Per-head Q/K RMSNorm (+896 params) | 13.17M | 512 (1.0×) | **`fp16`** | 1.5269 | 4.0981 | 46,989.5 | 2,871.7 | 17.7 |
| `v6b_2026_muon_fp16` | **Phase E:** + Muon (`lr=0.02`) + AuxAdam (`6e-4`) | 13.17M | 512 (1.0×) | **`fp16`** | 1.4554 | 3.9062 | 43,709.0 | 2,829.5 | 19.1 |
| `v6c_2026_frontier_moe_fp16` | **Capstone:** MLA + MoE + QK-Norm + Router-Safe Muon | 30.75M (13.20M) | **80 (6.4×)** | **`fp16`** | **1.4355** | **3.8528** | 21,954.9 | 3,926.4 | 37.9 |

![Tier-1 Convergence Curves](docs/figures/02_tier1_training_curves.png)

### Key Architectural Attribution Notes
* **Pre-LayerNorm + Decoder-Only (`v1b → v2`, `−0.3913 bpb`, `−18.15%`):** Removing Post-LN gradient pathologies allowed immediate learning at `lr=6e-4, warmup=150` (where `v1` stalled at `2.7098`), while Decoder-Only doubled autoregressive gradient density (512 targets/window vs 256).
* **RoPE (`v2 → v3a`, `−0.0844 bpb`, `−4.78%`):** Relative rotary geometry beat learned positional lookup tables with 131K *fewer* parameters, surpassing `v2`'s 50M-token score by step 1,000 (32.8M tokens).
* **RMSNorm (`v3a → v3b`, `+0.0034 bpb`, `+0.20%`):** Pure efficiency trade—statistically indistinguishable from LayerNorm (`0.35σ`). Unfused Python RMSNorm added `+231 MB` VRAM and `−0.68%` speed relative to PyTorch's fused CUDA `LayerNorm` kernel.
* **SwiGLU + bias-free (`v3b → v3c`, `−0.1017 bpb`, `−6.04%`):** Largest single architectural jump of the LLaMA-1 era; `v3c` beat `v2`'s entire 50M-token run by step 750 (24.6M tokens).
* **GQA (`v4a → v4b`, `+0.0180 bpb`) & MLA (`v4b → v5b`, `+0.0121 bpb`):** Both compress inference KV-cache sharply (`4.0×` and `6.4×`) for a ~1–2% quality trade at tiny `d_model=256` width, where `d_nope=16` per head slightly bottlenecks content matching compared to DeepSeek-V3's `d_nope=128`.
* **QK-Norm (`v4a_fp16 → v6a`, `−0.0515 bpb`, `−3.26%`, `5.27σ`):** Adding just **896 parameters** of per-head Q/K RMSNorm prevented attention-logit saturation and beat the 30.75M `v5a` MoE run (`1.5598`).
* **Muon (`v6a → v6b`, `−0.0715 bpb`, `−4.68%`, `7.32σ`):** 5-step quintic Newton-Schulz orthogonalization on 2D hidden weights delivered the largest single post-SwiGLU gain, used **`−42.2 MB` less VRAM** than AdamW (one momentum buffer vs two), and reached `v6a`'s full 50M-token quality by step 1,000 (**34% fewer tokens**).

---

## 4. Phase D: Multi-Seed Variance Floor & Statistical Significance

To prevent over-interpreting small deltas, `v4a_2024_flash_fused_fp16` was trained across three independent seeds (`42`, `1337`, `2025`), varying both weight initialization and random shard sampling order:

| Seed | Best `val_bpb` | Final `val_loss` | Speed (tok/s) | Peak VRAM (MB) |
| :---: | :---: | :---: | :---: | :---: |
| `42` | 1.5784 | 4.2362 | 60,887.5 | 2,416.6 |
| `1337` | 1.5926 | 4.2745 | 60,974.0 | 2,416.6 |
| `2025` | 1.5971 | 4.2864 | 61,008.4 | 2,416.6 |
| **Mean ± Std** | **`1.5894 ± 0.0098`** | **`4.2657 ± 0.0262`** | **`60,956.6 ± 62.3`** | **`2,416.6 ± 0.0`** |

Because every primary leaderboard run used **paired `seed=42`** (identical batch sequence), true paired variance is tighter than the unpaired `σ = 0.0098`. Even against this conservative unpaired bar:

| Ablation Step (Paired `seed=42`) | `Δ val_bpb` | Signal / `σ` | Verdict |
| :--- | :---: | :---: | :--- |
| `v1 → v1b` (500-step warmup) | `−0.5538` | **56.7σ** | Decisive |
| `v1b → v2` (GPT-2 Pre-LN Decoder) | `−0.3913` | **40.0σ** | Decisive |
| `v2 → v3a` (+RoPE) | `−0.0844` | **8.6σ** | Decisive |
| `v3a → v3b` (+RMSNorm) | `+0.0034` | 0.35σ | True parity (noise floor) |
| `v3b → v3c` (+SwiGLU, bias-free) | `−0.1017` | **10.4σ** | Decisive |
| `v3c → v4a` (SDPA + fused RMSNorm) | `−0.0043` | 0.44σ | True parity (systems-only) |
| `v4a bf16 → fp16` (Native T4 SDPA) | `+0.0007` | 0.07σ | Exact numerical parity |
| `v4a → v4b` (GQA 4× KV) | `+0.0180` | 1.84σ | Moderate trade-off |
| `v4b → v5a` (Sparse MoE on GQA) | `−0.0359` | **3.67σ** | Decisive |
| `v4b → v5b` (MLA vs GQA) | `+0.0121` | 1.24σ | Small-scale trade-off |
| `v5b → v5c` (Sparse MoE on MLA) | `−0.0232` | 2.37σ | Clear improvement |
| `v4a_fp16 → v6a` (+QK-Norm) | `−0.0515` | **5.27σ** | Decisive |
| `v6a → v6b` (+Muon Optimizer) | `−0.0715` | **7.32σ** | Decisive |
| `v5c → v6c` (MLA+MoE + QK-Norm + Muon) | `−0.1490` | **15.25σ** | Decisive (super-additive) |
| `v6b → v6c` (Dense Muon → Frontier MoE) | `−0.0199` | **2.04σ** | New Tier-1 record + 6.4× KV |

---

## 5. Phase F: Tier-2 Chinchilla Validation (200M Tokens)

To test whether rankings hold beyond 50M tokens (~3.8 tok/active-param), four era champions were trained 4× longer (**200M tokens**, 6,103 steps, ~15.2 tok/active-param) in native `fp16`:

![Tier-2 Chinchilla Crossover](docs/figures/03_tier2_chinchilla_crossover.png)

| Model (Tier-2, `fp16`) | Total (Active) Params | Tok / Active Param | Final `val_loss` | Best `val_bpb` | Speed (tok/s) | Peak VRAM (MB) | Runtime (min) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `t2_v2_2019_gpt2_fp16` | 13.29M (13.29M) | 15.05 | 3.6992 | 1.3783 | 29,330.0 | 5,232.4 | 113.6 |
| `t2_v4a_2024_flash_fused_fp16` | 13.17M (13.17M) | 15.18 | 3.5864 | 1.3363 | **61,045.6** | **2,416.6** | **54.6** |
| `t2_v5c_2025_deepseek_v3_fp16` | 30.75M (13.20M) | 15.15 *(6.50 / total)* | 3.5359 | 1.3175 | 33,018.7 | 3,581.0 | 100.9 |
| `t2_v6b_2026_muon_fp16` | 13.17M (13.17M) | 15.18 | **3.4832** | **1.2978** | 45,582.2 | 2,829.5 | 73.1 |

### Step-by-Step Trajectory & The MoE Ranking Flip

| Step | Tokens (M) | `v2` | `v4a` | `v5c` | `v6b` | `v5c − v4a` | `v6b − v5c` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1,000 | 32.8 | 1.8025 | 1.6274 | 1.6364 | 1.5434 | `+0.0090` | `−0.0930` |
| 2,000 | 65.6 | 1.5454 | 1.4640 | 1.4839 | 1.4477 | `+0.0199` | `−0.0362` |
| 3,000 | 98.3 | 1.4572 | 1.4044 | 1.4042 | 1.4019 | **`−0.0002`** | `−0.0023` |
| 4,000 | 131.1 | 1.4159 | 1.3696 | 1.3590 | 1.3619 | `−0.0106` | `+0.0029` |
| 5,000 | 163.9 | 1.3921 | 1.3480 | 1.3320 | 1.3250 | `−0.0161` | `−0.0070` |
| 6,000 | 196.6 | 1.3795 | 1.3368 | 1.3188 | 1.2998 | `−0.0181` | `−0.0190` |
| 6,102 | 200.0 | 1.3783 | 1.3363 | 1.3175 | **1.2978** | **`−0.0188`** | **`−0.0197`** |

* **Why MoE flips at ~98M tokens:** At 50M tokens, `v5c`'s 30.75M total weights only see `1.6` tokens/parameter, so MLA's `d_nope=16` tax masks MoE's capacity advantage. Once `v5c` crosses ~100M tokens, sparse capacity takes over, beating dense `v4a` by **−1.41%** (`−0.0505 nats`) while still compressing KV-cache **6.4×**.
* **Muon dominates at convergence too:** `t2_v6b` hits `1.2978 val_bpb`—beating `v2` by **−5.84%**, `v4a` by **−2.88%**, and `v5c` by **−1.49%** while running **1.38× faster** than `v5c` at **−21.0% lower VRAM**.
* **Epoch-2 caveat:** 200M tokens represent ~2.0 epochs over the frozen 100M-token FineWeb-Edu shard. Although `val_loss` continued falling smoothly through step 6,102 for every model, single-batch `train_loss` includes `0.1` dropout noise, so `val_loss < train_loss` does not rule out mild epoch-2 memorization—and `v5c`'s narrower `val − train` gap (`−0.0789` vs `−0.1315` nats for `v4a`) is consistent with its 2.33× larger total parameter count fitting repeated tokens slightly more tightly.

---

## 6. Systems & Hardware Findings (Phases A, B, and C)

### 6.1 Phase B: Turing (SM75) `bfloat16` Fallback vs Native `fp16` SDPA

![Systems Precision Benchmark](docs/figures/05_systems_fp16_vs_bf16.png)

* **Turing `bf16` SDPA trap:** FlashAttention-2 requires Ampere+ (SM80+), and xFormers Memory-Efficient Attention on T4 (SM75) does not support `bfloat16`. Calling `F.scaled_dot_product_attention` under `autocast(bfloat16)` silently falls back to the `fp32` Math backend—inflating `v4a` peak VRAM from `5,682 MB` (`v3c`) to `6,506 MB`.
* **Native `fp16` + `GradScaler` fix:** Switching `--dtype fp16` unlocks T4 fp16 Tensor Cores and Memory-Efficient SDPA, collapsing `v4a` VRAM by **−62.9%** (`6,506 → 2,417 MB`) and boosting throughput **4.59×** (`13.3k → 60.9k tok/s`).
* **Control proof on `v2`:** Running explicit $O(N^2)$ `v2` in `fp16` sped up GEMMs **2.24×** (`13.1k → 29.3k tok/s`) but left peak VRAM **unchanged at `5,232.4 MB`**, proving `fp16` alone cannot break the attention memory wall without IO-aware SDPA.
* **Hidden `nn.RMSNorm` dtype warning:** Under `autocast(fp16/bf16)`, `nn.RMSNorm` master weights remain `fp32`, triggering PyTorch's unfused fallback warning (`input dtype = Half, weight dtype = float, Cannot dispatch to fused implementation`). This explains why adding 28 per-head Q/K RMSNorms in `v6a` cost `−22.8%` throughput (`60.9k → 47.0k tok/s`) and `+455 MB` VRAM.

### 6.2 Phase A: Real Silicon KV-Cache & Autoregressive Decode Sweep

![KV Cache Silicon Benchmark](docs/figures/04_kv_cache_silicon_bench.png)

Using `scripts/bench_inference.py` (14 layers, `fp16`, zero-copy GQA head-group broadcasting, and DeepSeek-V2/V3 MLA weight absorption):

| Serving Load `(Batch, Ctx)` | `v4a` MHA (`8Q/8KV`) | `v4b` GQA (`8Q/2KV`) | `v5b` MLA (`d_c=64, d_r=16`) |
| :--- | :---: | :---: | :---: |
| `(64, 4096)` Actual KV / Peak | 3,584 / 3,615 MB | 896 / 1,045 MB | 560 / 845 MB |
| `(128, 8192)` Actual KV / Peak | 14,336 / 14,416 MB | 3,584 / 4,141 MB (**4.00×**) | 2,240 / 3,341 MB (**6.40×**) |
| `(256, 8192)` Status / Peak | **OOM** *(needs 28.7 GB)* | **OK** (`8,269 MB`) | **OK** (`6,670 MB`) |
| `(256, 16384)` Status | **OOM** | **OOM** | **OOM** *(cuBLAS broadcast copy)* |

**Eager cuBLAS broadcast materialization:** At `(256, 8192)`, `peak_vram − actual_kv` was `1,101 MB` for GQA and `2,190 MB` for MLA. In eager PyTorch, `torch.matmul` on broadcast tensors forces cuBLAS batched GEMM to materialize an expanded contiguous copy in HBM (`256 × 8 × 8192 × 64 × 2B = 2,048 MB` for MLA, doubling to `4,096 MB` at `ctx=16384`). That scratchpad copy—not the KV cache itself—caused eager MLA to OOM at `(256, 16384)`, demonstrating empirically why production serving requires fused SRAM kernels (FlashMLA / FlashDecoding).

### 6.3 Phase C & F: Auxiliary-Loss-Free MoE Router Telemetry

![MoE Router Telemetry](docs/figures/06_moe_router_telemetry.png)

Across all 6,103 steps (200M tokens) of `t2_v5c_2025_deepseek_v3_fp16`, DeepSeek-V3's online `expert_bias` update (`bias += 1e-3 · sign(avg_load − expert_load)`) kept normalized routing entropy at **`norm_H = 1.0000`** on every evaluation checkpoint. Final global expert shares at step 6,102 were `[12.49, 12.50, 12.47, 12.51, 12.51, 12.51, 12.50, 12.51]%` (ideal `12.50%`), while `max|expert_bias|` grew smoothly from `0.257` (step 1,000) to `0.494` (step 6,102).

---

## 7. Limitations & Future Work

1. **Scale regime (`13M–30.75M`):** At `d_model=256`, MLA's `d_nope=16` head dimension is far tighter than DeepSeek-V3's `d_nope=128`, explaining MLA's small-scale `+0.76%` gap vs GQA.
2. **Single-epoch Tier-2 corpus:** Repeating a 100M-token shard for 2 epochs is standard in small-GPU studies, but a fresh 200M-token FineWeb-Edu slice would cleanly separate epoch-2 memorization from true scaling.
3. **Tier-2 `v6c` follow-up:** In Tier-1 (50M tokens), `v6c_2026_frontier_moe_fp16` (MLA + Sparse MoE + QK-Norm + router-safe Muon) set a new overall 50M-token record at **`1.4355 val_bpb`** (`−9.41%` / `15.25σ` vs `v5c`, `−1.37%` vs dense `v6b`, with `norm_H = 1.0000` from step 250 onward). Extending `v6c` to 200M tokens on a fresh multi-shard corpus is the natural next scaling test.

---

## Mechanistic Diagnostics: Why QK-Norm + Muon Win

To look *inside* the trained SafeTensors checkpoints beyond aggregate `val_bpb`, `scripts/diagnose.py` runs four 512-token educational evaluation windows on CPU and records (A) cross-entropy loss by token position (`0..511`) and (B) per-layer peak attention logit magnitude `max |Q·Kᵀ / √d|` and normalized attention entropy across all 14 layers (`results/mechanistic_diagnostics.json`).

![Mechanistic Diagnostics](docs/figures/07_mechanistic_diagnostics.png)

| Model | Early Loss (`8–63`) | Late Loss (`256–511`) | Context Gain | Peak `|Q·Kᵀ / √d|` | Mean Norm. Entropy (`H`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`v2` · 2019 GPT-2 (50M, No QK-Norm)** | 5.5439 | 5.3222 | +0.2217 | **100.13** | 0.7535 |
| **`v6c` · 2026 MLA+MoE+QK+Muon (50M)** | 4.7324 | 4.5411 | +0.1913 | **10.94** *(9.2× lower)* | 0.6770 |
| **`t2_v6b` · 2026 Dense QK+Muon (200M)** | **4.3598** | **4.1879** | +0.1718 | **16.20** *(6.2× lower)* | **0.5736** |

* **9.2× Attention Logit Stabilization:** Unnormalized 2019 GPT-2 (`v2`) develops severe attention logit spikes (`Peak |logit| = 100.13`) while maintaining diffuse average attention (`Mean H = 0.7535`). Per-head QK-Norm bounds peak logits to `10.94` (`v6c`) and `16.20` (`t2_v6b`) while allowing sharper, more selective attention (`Mean H = 0.5736`).
* **Consistent Positional Advantage:** At every 16-token bucket across the 512-token context window, `v6c` beats `v2` by `−0.78 nats` at the same 50M-token budget, and `t2_v6b` extends that gap to `−1.13 nats`.

Reproduce on CPU in ~60 seconds from the hosted Hugging Face SafeTensors checkpoints:

```bash
uv run --extra cpu --extra viz --with huggingface_hub --with safetensors --with tokenizers   python scripts/diagnose.py
```

---

