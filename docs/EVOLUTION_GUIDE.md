# Architecture & Optimizer Evolution Guide (2017 → 2026)

A first-principles, transition-by-transition diff across all **11 architectures and 13 milestones** in this repository. Every section isolates the **exact mathematical change**, **tensor shapes**, **motivation**, and **measured Tesla T4 impact** under the same frozen FineWeb-Edu 100M shard and ~13.2M active-parameter budget.

> Run `uv run --extra cpu python scripts/model_summary.py` to inspect live parameter counts, KV-cache sizes, and analytical FLOPs directly from the PyTorch models.

---

## Quick Reference: Every Transition at a Glance

| Transition | Single Variable Changed | Tier-1 `Δ val_bpb` (50M) | Signal / `σ` | Key Systems / Serving Effect |
| :--- | :--- | :---: | :---: | :--- |
| `v1 → v1b` | Lower LR (`3e-4`) + 500-step warmup | `−0.5538` (`−20.4%`) | **56.7σ** | Unblocks Post-LN training instability |
| `v1b → v2` | Post-LN Enc-Dec → Pre-LN Causal Decoder | `−0.3913` (`−18.2%`) | **40.0σ** | `2.0×` FLOPs/tok & `2.27×` VRAM (explicit $512^2$ attn) |
| `v2 → v3a` | Learned `pos_emb` → RoPE ($\theta=10^4$) | `−0.0844` (`−4.78%`) | **8.6σ** | Drops `131K` params; `−6.5%` unfused Python RoPE cost |
| `v3a → v3b` | `nn.LayerNorm` → Pure-Python `RMSNorm` | `+0.0034` (`+0.20%`) | 0.35σ *(parity)* | `+231 MB` VRAM (`fp32` intermediates without kernel fusion) |
| `v3b → v3c` | GELU + biases → SwiGLU (`d_ff=688`) bias-free | `−0.1017` (`−6.04%`) | **10.4σ** | `+220 MB` VRAM (extra gate activation) |
| `v3c → v4a (bf16)` | Explicit $O(N^2)$ → SDPA + `nn.RMSNorm` | `−0.0043` (`−0.27%`) | 0.44σ *(parity)* | Turing `bf16` falls back to `fp32` Math SDPA (`+825 MB`) |
| `v4a (bf16 → fp16)` | Emulated `bf16` → Native T4 `fp16` + Scaler | `+0.0007` (`+0.04%`) | 0.07σ *(parity)* | **4.59×** faster (`60.9k tok/s`), **−62.9%** VRAM (`2.42 GB`) |
| `v4a → v4b` | MHA (`8Q/8KV`) → GQA (`8Q/2KV`) + `d_ff=816` | `+0.0180` (`+1.14%`) | 1.84σ | **4.00×** smaller inference KV-cache on silicon |
| `v4b → v5a` | Dense SwiGLU → DeepSeek-V3 MoE (`1S+8R, top-2`) | `−0.0359` (`−2.25%`) | **3.67σ** | `2.33×` total params (`30.75M`), same `13.20M` active/tok |
| `v4b → v5b` | GQA (`128` KV) → MLA (`d_c=64, d_r=16 = 80`) | `+0.0121` (`+0.76%`) | 1.24σ | **6.40×** smaller inference KV-cache vs MHA (`1.60×` vs GQA) |
| `v5b → v5c` | MLA Dense → MLA + Sparse MoE (DeepSeek-V3) | `−0.0232` (`−1.44%`) | 2.37σ | Flips **ahead of dense `v4a` by `−1.41%`** at 200M tokens; `norm_H=1.0000` |
| `v4a_fp16 → v6a` | + Per-head `Q/K RMSNorm` (`+896` params) | `−0.0515` (`−3.26%`) | **5.27σ** | Beats 30.75M `v5a` MoE with 896 params |
| `v6a → v6b` | AdamW → Hybrid Muon (`lr=0.02`) + AuxAdam | `−0.0715` (`−4.68%`) | **7.32σ** | **`1.4554` (50M) / `1.2978` (200M)**; `−42 MB` VRAM vs AdamW |
| `v5c → v6c` | MLA+MoE + Per-head Q/K RMSNorm + Router-safe Muon | `−0.1490` (`−9.41%`) | **15.25σ** | **New Tier-1 record `1.4355`** + **6.4× KV** + `norm_H=1.0000` |

---

## 1. `v1` & `v1b` — 2017 Vaswani Transformer (`models/v1_2017_vaswani/model.py`)

**Architecture:** 6-layer Encoder + 6-layer Decoder (`13,156,352` params), sinusoidal positional encodings, **Post-LayerNorm** residuals, and ReLU FFN (`d_ff=1024`). Prefix-LM framing feeds `x[:, :256]` into the encoder and autoregressively predicts `x[:, 256:]` in the decoder.

$$\text{Post-LN: } h_{\ell+1} = \text{LayerNorm}\!\left(h_\ell + \text{Sublayer}(h_\ell)\right)$$

**Why `v1` stalled (`2.7098`) and `v1b` recovered (`2.1560`):** Placing `LayerNorm` *outside* the residual path forces gradients at initialization to pass through normalization Jacobians at every layer, amplifying early-step variance. Under the shared `lr=6e-4, warmup=150` schedule, `v1` could barely move; cutting LR to `3e-4` with a 500-step warmup (`v1b`) unlocked `-0.5538 bpb`.

**Systems note:** Because the encoder processes 256 tokens and the decoder processes 256 tokens per 512-token window, `v1` executes only **`15.07 MFLOPs/input-token`** (half of `v2`'s `30.2 MFLOPs/tok`) and materializes $18 \times 256^2$ attention entries instead of $14 \times 512^2$—explaining its fast `29k tok/s` speed and low `2.31 GB` VRAM.

---

## 2. `v2` — 2019 GPT-2 Pre-LN Decoder (`models/v2_2019_gpt2/model.py`)

**What changed:** Drops the encoder-decoder split for a unified **14-layer causal decoder** (`13,285,376` params) with **Pre-LayerNorm**, learned positional embeddings (`512 × 256`), GELU MLP, and depth-scaled residual init ($\sigma = 0.02 / \sqrt{2L}$).

$$\text{Pre-LN: } h_{\ell+1} = h_\ell + \text{Sublayer}\!\left(\text{LayerNorm}(h_\ell)\right)$$

**Why it works:** The identity skip connection creates an unobstructed gradient highway from the final loss straight back to `tok_emb`, allowing immediate convergence at `lr=6e-4, warmup=150` (`2.7098 → 1.7647`, and `−18.15%` vs stabilized `v1b`). Decoder-only training also doubles gradient density (512 targets/window instead of 256).

**The memory wall revealed:** Materializing explicit $512 \times 512$ score matrices across 14 layers (`3.11×` more elements than `v1`) jumped VRAM from `2,307 MB → 5,232 MB`.

---

## 3. `v3a` → `v3b` → `v3c` — 2021–2023 LLaMA-1 Era

### `v3a` (+RoPE · `models/v3a_2021_rope/model.py`)
Removes `pos_emb` (`−131,072` params → `13,154,304`) and rotates `Q` and `K` by position-dependent angles inside every attention head:

$$\text{RoPE}(x_m) = x_m \odot \cos(m\theta) + \text{rotate\_half}(x_m) \odot \sin(m\theta)$$

Because $q_m^\top k_n$ depends strictly on relative offset $(m - n)$, `v3a` dropped `val_bpb` by **`−0.0844` (`−4.78%`, `8.6σ`)** with fewer parameters.

### `v3b` (+RMSNorm · `models/v3b_2022_rmsnorm/model.py`)
Replaces all 29 `LayerNorm` modules with **RMSNorm** (`−7,424` bias params → `13,146,880`), dropping mean subtraction:

$$\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2 + \epsilon}} \odot g$$

Result: **statistical quality parity** (`+0.0034 bpb`, `0.35σ`). Implemented in pure Python, however, it materialized `fp32` intermediates across 29 norms (`+231 MB` VRAM, `−0.68%` speed vs fused CUDA `LayerNorm`), motivating native kernel fusion in `v4a`.

### `v3c` (+SwiGLU & Bias-Free Linears · `models/v3c_2023_swiglu/model.py`)
Drops all linear biases and replaces the 2-matrix GELU FFN (`d_ff=1024`) with the 3-matrix gated **SwiGLU** FFN (`d_ff=688` ≈ $\frac{2}{3} \cdot 4 d_{\text{model}}$, exact `13,171,968` params):

$$\text{SwiGLU}(x) = \left(\text{SiLU}(x W_{\text{gate}}) \odot (x W_{\text{up}})\right) W_{\text{down}}$$

Result: **`−0.1017 bpb` (`−6.04%`, `10.4σ`)**—the single largest quality leap of the `v3` era, cutting training tokens needed to beat `v2` by more than half.

---

## 4. `v4a` & `v4b` — 2023–2024 Systems & KV-Compression Era

### `v4a` (IO-Aware SDPA + `nn.RMSNorm` · `models/v4a_2024_flash_fused/model.py`)
Zero mathematical change from `v3c` (identical `13,171,968` params); swaps explicit $O(N^2)$ attention for `F.scaled_dot_product_attention(..., is_causal=True)` and Python `RMSNorm` for `nn.RMSNorm`.

* **The Turing (SM75) `bfloat16` trap:** Under `bf16`, T4 silently fell back to the `fp32` Math SDPA backend (`6,506 MB` VRAM, `13.3k tok/s`).
* **Native `--dtype fp16` + `GradScaler`:** Unlocks T4 fp16 Tensor Cores and Memory-Efficient SDPA, delivering **`60,887.5 tok/s` (`4.59×`)** and **`2,416.6 MB` VRAM (`−62.9%`)** at `+0.0007 bpb` parity.

### `v4b` (Grouped-Query Attention · `models/v4b_2024_gqa/model.py`)
Shrinks KV heads from `8 → 2` (`n_heads=8, n_kv_heads=2`, `4` query heads per KV group) and reallocates the freed weights into SwiGLU (`d_ff=688 → 816`) for an **exact `+0` parameter delta (`13,171,968`)**.

```text
MHA (v4a): K, V shape = (B, 8, T, 32)  -> 512 floats/tok/layer (1.0×)
GQA (v4b): K, V shape = (B, 2, T, 32)  -> 128 floats/tok/layer (4.0× smaller KV-cache)

```

Result: exact **4.00×** silicon KV-cache reduction in Phase A (`14,336 → 3,584 MB` at `B=128, Ctx=8192`) for a `+1.14%` (`+0.0180 bpb`) small-scale quality trade.

---

## 5. `v5a` → `v5b` → `v5c` — 2024–2025 DeepSeek-V3 Era

### `v5a` (Fine-Grained Sparse MoE · `models/v5a_2025_moe/model.py`)

Replaces `v4b`'s dense `d_ff=816` MLP with **1 always-on shared expert (`d_ff=272`) + 8 routed experts (`d_ff=272`, top-2 active)** → active width `3 × 272 = 816`, active params `13.20M` (`+0.22%`), total params **`30.75M` (`2.33×` capacity)**.

$$\text{Route}(x) = \text{TopK}\!\left(\sigma(x W_r) + b_{\text{expert}},\, k=2\right), \quad b_{\text{expert}} \leftarrow b_{\text{expert}} + \gamma \cdot \text{sign}(\bar{c} - c)$$

Uses DeepSeek-V3's **auxiliary-loss-free** online bias update so cross-entropy gradients stay completely unpolluted. Result: **`1.5598 val_bpb`** (`−2.25%`, `3.67σ` vs `v4b`).

### `v5b` (Multi-Head Latent Attention · `models/v5b_2025_mla/model.py`)

Compresses `K` and `V` jointly into a low-rank latent vector $c_{KV} \in \mathbb{R}^{64}$ plus a single shared decoupled RoPE key $k^R \in \mathbb{R}^{16}$, then up-projects content keys (`d_nope=16`) and values (`d_v=32`) across 8 heads (`d_ff=800`, `13,172,864` dense params):

```text
Training forward:  x (256) -> c_kv (64) -> W_uk -> K_nope (8×16), W_uv -> V (8×32)
                           -> W_kr -> k_rope (1×16, shared)
Inference cache:   store ONLY [c_kv (64), k_rope (16)] = 80 floats/tok/layer (6.4× smaller than MHA)
Weight absorption: absorb W_uk into q_nope and W_uv into latent_out -> never expand c_kv across T!

```

Verified exact (`max diff = 1.04e-7` in `tests/test_mla_absorption.py`) and **6.40×** smaller KV-cache on T4 silicon. At tiny `d_model=256`, `d_nope=16` incurs a `+0.76%` (`+0.0121 bpb`) gap vs GQA.

### `v5c` (DeepSeek-V3 Mini Capstone · `models/v5c_2025_deepseek_v3/model.py`)

Combines `v5b` MLA (**6.4× KV compression**) + `v5a` Fine-Grained MoE (`d_ff_shared=256, d_ff_routed=272`, `13.20M` active / `30.75M` total) + per-eval router telemetry.

* **Zero expert collapse:** `norm_H = 1.0000` across all 6,103 steps (200M tokens); steady-state per-layer load `12.41%–12.70%`.
* **The Chinchilla crossover:** Trails dense `v4a` by `+0.0062 bpb` at 50M tokens, crosses over at ~98M tokens, and **beats `v4a` by `−0.0188 bpb` (`−1.41%`)** at 200M tokens (`1.3175` vs `1.3363`).

---

## 6. `v6a` & `v6b` — 2025–2026 Frontier (QK-Norm + Muon)

### `v6a` (Per-Head QK-Norm · `models/v6a_2025_qknorm/model.py`)

Adds `nn.RMSNorm(head_dim=32)` to `Q` and `K` right before RoPE (`+896` params → `13,172,864`):

$$q \leftarrow \text{RMSNorm}_Q(q), \quad k \leftarrow \text{RMSNorm}_K(k)$$

Bounding query and key norms prevents attention-logit spikes and entropy collapse—delivering **`−0.0515 bpb` (`−3.26%`, `5.27σ`)** over `v4a_fp16` and beating 30.75M `v5a` MoE (`1.5269` vs `1.5598`).

### `v6b` (Hybrid Muon + AuxAdam Optimizer · `harness/muon.py`)

Keeps `v6a`'s exact `13,172,864` dense architecture, but replaces AdamW on all 2D hidden matrices with **Muon** (`muon_lr=0.02`, Nesterov momentum `0.95` + 5-step quintic Newton-Schulz orthogonalization with Moonlight/Kimi K2 RMS scaling $0.2\sqrt{\max(m, n)}$), while keeping AdamW (`6e-4`) on embeddings, `lm_head`, and 1D norms:

$$X_0 = \frac{M_t}{\|M_t\|_F + \epsilon}, \quad X_{k+1} = a X_k + (b X_k X_k^\top + c (X_k X_k^\top)^2) X_k \quad (k=0\dots 4)$$

Orthogonalizing the momentum update equalizes singular values across gradient directions—preventing dominant directions from drowning out rarer features. Result:

* **Tier-1 (50M):** **`1.4554 val_bpb`** (`−7.79%`, `12.6σ` vs `v4a_fp16`; `−32.50%`, `71.7σ` vs `v1b`), using **`−42.2 MB` less VRAM** than AdamW.
* **Tier-2 (200M):** **`1.2978 val_bpb`**—first sub-1.30 model, beating 2019 GPT-2 (`1.3783`) by `−5.84%` in **34.4% fewer tokens** and **2.37× less wall-clock time**, and beating 30.75M `v5c` (`1.3175`) at **1.38× higher speed** and **−21.0% lower VRAM**.
