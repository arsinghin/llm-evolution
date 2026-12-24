# Open Research Questions & `v7` Experiment Backlog

This repository is not a closed archive—it is a controlled **15-to-30-minute Tesla T4 research lab**. Every experiment below tests a concrete, falsifiable frontier hypothesis against our frozen FineWeb-Edu 100M shard, shared 8,192-vocab BPE tokenizer, and paired `seed=42` baseline.

**Baselines to beat (Tier-1, 50M tokens, `fp16`, Tesla T4):**
* **Dense Champion (`v6b_2026_muon_fp16`):** `1.4554 val_bpb` (`13.17M` params · `43.7k tok/s` · `2,830 MB` VRAM · `19.1 min`)
* **Sparse MoE + MLA Champion (`v6c_2026_frontier_moe_fp16`):** `1.4355 val_bpb` (`30.75M` total / `13.20M` active · `6.4x` KV compression · `37.9 min`)
* **Statistical Noise Floor (Phase D, 3-seed `v4a_fp16`):** `σ = 0.0098 val_bpb` (look for `|Δ| ≥ 0.020 bpb` / `≥ 2σ` to claim a clear win).

---

## 1. Value Residuals (`ResFormer` / `modded-nanogpt`)
* **Hypothesis:** Mixing Layer-0 value projections (`v_0`) into every deeper layer's values—`v_l = (1 - λ_l) * v_l + λ_l * v_0` with a learnable per-layer scalar `λ_l`—preserves early lexical features and improves `val_bpb` at near-zero parameter and latency cost (`+14` scalar params).
* **Baseline:** `v6b_2026_muon_fp16` (`1.4554 val_bpb`).
* **Implementation footprint:** ~12 lines in `models/v7a_value_residual/model.py` (clone `v6a_2025_qknorm`, return `v_0` from block 0, pass into blocks `1..13`).
* **Estimated T4 time:** ~19 minutes.

## 2. Attention Logit Soft-Capping (`tanh`) vs. QK-Norm
* **Hypothesis:** Gemma-2's attention logit soft-capping (`cap * tanh(logits / cap)`, e.g. `cap = 30.0` or `50.0`) prevents attention-logit spikes just like QK-Norm, **without** paying the 28-module `nn.RMSNorm` unfused dtype-mismatch tax (`−22.8%` throughput on T4 `fp16`).
* **Baseline:** `v4a_2024_flash_fused_fp16` (`1.5784`, `60.9k tok/s`) vs. `v6a_2025_qknorm_fp16` (`1.5269`, `47.0k tok/s`).
* **Key question:** Can soft-capping match `v6a`'s `−0.0515 bpb` gain while retaining `>55k tok/s` throughput, or does explicit `tanh` force a fallback out of Memory-Efficient SDPA on Turing (SM75)?
* **Estimated T4 time:** ~15–20 minutes.

## 3. Differential Attention (`DiffTransformer`)
* **Hypothesis:** Splitting attention heads into paired maps `softmax(Q1 K1^T / √d) - λ * softmax(Q2 K2^T / √d)` cancels common-mode attention noise and sharpens long-range retrieval.
* **Baseline:** `v6b_2026_muon_fp16` (`1.4554 val_bpb`), parameter-matched to `13.17M`.
* **Key question:** Does differential noise cancellation help at `d_model=256, seq_len=512`, or does halving effective head dimension (`32 → 16` per sub-map) bottleneck capacity the same way MLA's `d_nope=16` did in `v5b`?
* **Estimated T4 time:** ~22 minutes.

## 4. Zero-Shot Context Length Extrapolation (`512 → 1024 / 2048`)
* **Hypothesis:** Even though all models trained at `seq_len=512`, `v3a` (RoPE), `v5b` (MLA), and `t2_v6b` (RoPE + QK-Norm + Muon) should extrapolate far more gracefully than `v2` (learned positional embeddings, which hard-stops at `512`).
* **Experiment:** Evaluate the hosted SafeTensors checkpoints (`v6c_2026_frontier_moe_fp16.safetensors`, `t2_v6b_2026_muon_fp16.safetensors`) with YaRN / NTK-aware RoPE base scaling (`rope_base = 10000 → 40000`) on `1024`- and `2048`-token validation windows.
* **Estimated T4 time:** < 5 minutes (eval-only, zero training required).

## 5. Fresh Multi-Shard Tier-2 `v6c` (200M Tokens, Zero Epoch-2 Repetition)
* **Hypothesis:** Our Tier-2 runs (`200M` tokens) completed 2.0 epochs over the frozen 100M-token shard. Training `v6c_2026_frontier_moe_fp16` (MLA + Sparse MoE + QK-Norm + router-safe Muon) on a **fresh 200M-token single-epoch FineWeb-Edu slice** should push well below `t2_v6b`'s `1.2978 val_bpb` while cleanly separating true scaling from epoch-2 memorization.
* **Estimated T4 time:** ~2.5 hours (`~22k tok/s` for 200M tokens).

## 6. Muon Hyperparameter & Newton-Schulz Step Sensitivity on MoE
* **Hypothesis:** `v6c` used the dense default `muon_lr=0.02` and `ns_steps=5`, which dropped throughput from `32.8k` (`v5c` AdamW) to `22.0k tok/s` because Newton-Schulz runs across all `14 × 9 × 3 = 378` expert matrices every step.
* **Experiment:** Sweep `ns_steps ∈ {3, 5}` and `muon_lr ∈ {0.01, 0.02, 0.03}` on `v6c` to find the Pareto frontier between `val_bpb`, router `max|bias|`, and wall-clock throughput.
* **Estimated T4 time:** ~35 minutes per point.

---

### Want to Claim One?
See [`CONTRIBUTING.md`](../CONTRIBUTING.md) for the exact 5-minute workflow to clone a baseline model, verify causality and parameter budgets in CI, run on a free Kaggle T4, and submit your result.
