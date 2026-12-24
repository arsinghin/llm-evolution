# Contributing a `v7` Experiment

`llm-evolution` is designed so anyone with a free Kaggle T4 (or local GPU) can test a real LLM architecture, systems, or optimizer hypothesis in **under 30 minutes** under strict scientific controls.

---

## The 5-Minute "Build `v7`" Workflow

### 1. Fork & Set Up Local CPU Verification
```bash
git clone https://github.com/arsinghin/llm-evolution.git
cd llm-evolution
uv sync --extra cpu --extra dev
uv run --extra cpu --extra dev pytest -q
```

### 2. Isolate a Single Variable
Copy the closest baseline model into a new folder—never bundle multiple unrelated changes in one ablation:
```bash
cp -r models/v6a_2025_qknorm models/v7a_your_idea
```
**Scientific control rules:**
* **Parameter matching:** Keep dense models within `±1.5%` of `13,171,968` total parameters (and sparse MoE models matched to `~13.20M` active parameters/token).
* **Apples-to-apples eval contract:** In `model.eval()`, compute loss strictly on `targets[:, eval_prefix_len:]` (default `eval_prefix_len=256`).
* **Zero future-token leakage:** Never allow token `t` to attend to or aggregate statistics from tokens `> t`.

### 3. Verify Causality & Contracts on CPU (Before Spending GPU Time)
Register your model in:
* `tests/test_causality.py` (`DECODER_MODELS`)
* `tests/test_contracts.py` (`EXPECTED_PARAMS`)
* `scripts/model_summary.py` (`MODELS`)

Then run the verification suite locally:
```bash
uv run --extra cpu --extra dev pytest -v
uv run --extra cpu python scripts/model_summary.py
```
If `test_strict_causal_invariance` and `test_eval_prefix_masking_contract` pass, your model is mathematically safe to benchmark.

### 4. Run the Controlled 50M-Token T4 Benchmark
Use the frozen FineWeb-Edu 100M shard, `--dtype fp16`, and paired `--seed 42`:
```bash
python harness/train.py   --model v7a_your_idea   --run-name v7a_your_idea_fp16   --dtype fp16   --optimizer muon   --muon-lr 0.02   --data-dir /tmp/data/frozen_fineweb_edu_100m   --budget-tokens 50000000   --micro-batch-size 16   --grad-accum-steps 4   --eval-every 250   --ckpt-every 250   --log-every 50
```

### 5. Submit Your PR
Include these 4 artifacts so reviewers can verify every number automatically:
1. `models/v7a_your_idea/model.py` (clean, readable PyTorch with docstring explaining the exact change).
2. Raw telemetry: append your row to `results/leaderboard.csv` and commit `results/v7a_your_idea_fp16_metrics.jsonl`.
3. Passing CI: `uv run --extra cpu --extra dev pytest -v` (automatically checks `val_loss / val_bpb = 2.68387` and zero CSV-to-JSONL drift).
4. A short PR description reporting `Δ val_bpb`, signal/noise vs. `σ = 0.0098`, throughput (`tok/s`), and peak VRAM (`MB`) against your chosen baseline.

> **Negative results are welcome.** A clean, verified null result (like `v3b` RMSNorm parity or `v4a` Turing `bf16` fallback) is just as valuable to the community as a new `val_bpb` record.
