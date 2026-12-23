# Reproducing `llm-evolution`

Every table, figure, and statistical claim in [`REPORT.md`](REPORT.md) is reproducible from this repository.

---

## 1. Environment Setup

This project uses [`uv`](https://docs.astral.sh/uv/) with locked dependencies (`uv.lock`, Python 3.12+):

```bash
# Local CPU verification, inspection, and figure generation
uv sync --extra cpu --extra dev --extra viz

# Run the full 43-test verification suite (causality, param budgets, MLA, Muon, sampling, raw logs)
uv run --extra cpu --extra dev pytest -v

# Inspect all 11 architectures (params, KV-cache footprint, analytical forward MFLOPs/token)
uv run --extra cpu python scripts/model_summary.py

# Regenerate all 6 publication figures (PNG + SVG) directly from results/
uv run --extra cpu --extra viz python scripts/plot_results.py

```

On Kaggle T4 (CUDA GPU), PyTorch is preinstalled; simply clone the repo and run commands with `python` directly (or open [`notebooks/kaggle_t4_runner.ipynb`](https://www.google.com/search?q=notebooks/kaggle_t4_runner.ipynb)).

---

## 2. Frozen Dataset & Shared Tokenizer

All 20 training runs share a single frozen **100M-token FineWeb-Edu shard** (`data/frozen_fineweb_edu_100m/`) and a shared **8,192-token BPE tokenizer**. Every model evaluates strictly on `targets[:, 256:]`, giving an invariant conversion factor `val_loss / val_bpb = 2.68387` across every run.

```bash
# Prepare the frozen 100M-token FineWeb-Edu shard and 8192-vocab BPE tokenizer
python harness/prepare_data.py --out-dir data/frozen_fineweb_edu_100m

```

---

## 3. Exact Benchmark Commands (Tesla T4, 15 GB VRAM)

> **Hardware note (Turing SM75):** Pass `--dtype fp16` on Tesla T4 to unlock native fp16 Tensor Cores and Memory-Efficient SDPA (`4.59×` faster, `−62.9%` VRAM vs. PyTorch's emulated `bfloat16` fallback). On Ampere+ GPUs (A100/H100/RTX 30xx+), `--dtype auto` selects native `bf16`.

### Phase A — Real Silicon KV-Cache & Decode Sweep (~5 min, no dataset needed)

```bash
python scripts/bench_inference.py --out-csv results/inference_kv_bench.csv

```

### Phase B — Native `fp16` SDPA vs. Emulated `bf16` Control (~14 min in `fp16`)

```bash
python harness/train.py \
  --model v4a_2024_flash_fused \
  --run-name v4a_2024_flash_fused_fp16 \
  --dtype fp16 \
  --data-dir data/frozen_fineweb_edu_100m \
  --budget-tokens 50000000 \
  --micro-batch-size 16 --grad-accum-steps 4 \
  --eval-every 250 --ckpt-every 250 --log-every 25

```

### Phase C — DeepSeek-V3 Mini (`v5c`: MLA + Sparse MoE + Router Telemetry, ~25 min)

```bash
python harness/train.py \
  --model v5c_2025_deepseek_v3 \
  --run-name v5c_2025_deepseek_v3_fp16 \
  --dtype fp16 \
  --data-dir data/frozen_fineweb_edu_100m \
  --budget-tokens 50000000 \
  --micro-batch-size 16 --grad-accum-steps 4 \
  --eval-every 250 --ckpt-every 250 --log-every 25

```

### Phase D — 3-Seed Statistical Variance Floor (~27 min for seeds 1337 & 2025)

```bash
for SEED in 42 1337 2025; do
  python harness/train.py \
    --model v4a_2024_flash_fused \
    --run-name v4a_2024_flash_fused_fp16_seed${SEED} \
    --dtype fp16 --seed ${SEED} \
    --data-dir data/frozen_fineweb_edu_100m \
    --budget-tokens 50000000 \
    --micro-batch-size 16 --grad-accum-steps 4 \
    --eval-every 250 --ckpt-every 250 --log-every 50
done

```

### Phase E — 2025–2026 Frontier (`v6a` QK-Norm + `v6b` Muon, ~37 min total)

```bash
# v6a: QK-Norm + AdamW
python harness/train.py \
  --model v6a_2025_qknorm --run-name v6a_2025_qknorm_fp16 \
  --dtype fp16 --optimizer adamw \
  --data-dir data/frozen_fineweb_edu_100m \
  --budget-tokens 50000000 --micro-batch-size 16 --grad-accum-steps 4

# v6b: QK-Norm + Muon (lr=0.02 on 2D hidden weights, AdamW 6e-4 on emb/1D)
python harness/train.py \
  --model v6a_2025_qknorm --run-name v6b_2026_muon_fp16 \
  --dtype fp16 --optimizer muon --muon-lr 0.02 \
  --data-dir data/frozen_fineweb_edu_100m \
  --budget-tokens 50000000 --micro-batch-size 16 --grad-accum-steps 4

```

### Phase F — Tier-2 Chinchilla Validation (200M Tokens, ~5.7 hrs total on T4)

```bash
# Run any of the 4 era champions at 200M tokens (6,103 steps):
#   v2_2019_gpt2, v4a_2024_flash_fused, v5c_2025_deepseek_v3 (adamw), v6a_2025_qknorm (muon)
python harness/train.py \
  --model v6a_2025_qknorm --run-name t2_v6b_2026_muon_fp16 \
  --dtype fp16 --optimizer muon --muon-lr 0.02 \
  --data-dir data/frozen_fineweb_edu_100m \
  --leaderboard results/leaderboard_tier2.csv \
  --budget-tokens 200000000 --micro-batch-size 16 --grad-accum-steps 4 \
  --eval-every 1000 --ckpt-every 1000 --log-every 250

```

---

## 4. Sampling From Any Trained Checkpoint

```bash
python scripts/sample.py \
  --model v6a_2025_qknorm \
  --ckpt checkpoints/t2_v6b_2026_muon_fp16/latest.pt \
  --tokenizer data/frozen_fineweb_edu_100m/tokenizer.json \
  --prompt "In large language models, attention mechanisms" \
  --max-new-tokens 128 --temperature 0.8 --top-k 40

```

