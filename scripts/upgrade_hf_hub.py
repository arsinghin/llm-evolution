"""Convert existing HF Hub .pt checkpoints to .safetensors and publish a rich Model Card.

Usage (from repo root):
  export HF_TOKEN="hf_..."
  uv run --extra cpu --with huggingface_hub --with safetensors --link-mode=copy \
    python scripts/upgrade_hf_hub.py
"""

import argparse
from pathlib import Path

import torch
from huggingface_hub import HfApi, hf_hub_download
from safetensors.torch import save_file

CHECKPOINTS = [
    {
        "stem": "v2_2019_gpt2_fp16",
        "arch": "v2_2019_gpt2",
        "budget_tokens": "50000000",
        "val_bpb": "1.7648",
    },
    {
        "stem": "v6c_2026_frontier_moe_fp16",
        "arch": "v6c_2026_deepseek_qknorm",
        "budget_tokens": "50000000",
        "val_bpb": "1.4355",
    },
    {
        "stem": "t2_v6b_2026_muon_fp16",
        "arch": "v6a_2025_qknorm",
        "budget_tokens": "200000000",
        "val_bpb": "1.2978",
    },
]

FIGURES = [
    ("docs/figures/01_tier1_evolution_ladder.png", "assets/01_tier1_evolution_ladder.png"),
    ("docs/figures/03_tier2_chinchilla_crossover.png", "assets/03_tier2_chinchilla_crossover.png"),
]

MODEL_CARD = """---
license: mit
language:
  - en
library_name: pytorch
tags:
  - pytorch
  - safetensors
  - llm
  - transformer
  - deepseek-mla
  - mixture-of-experts
  - qk-norm
  - muon
  - fineweb-edu
  - ablation-study
---

# llm-evolution Checkpoints (2017 -> 2026)

SafeTensors (`fp16`) inference weights and the shared 8,192-vocab BPE tokenizer from the [`arsinghin/llm-evolution`](https://github.com/arsinghin/llm-evolution) controlled ablation study — **21 training runs, 1.65B tokens, and ~17.9 GPU-hours on a single NVIDIA Tesla T4**.

Every model shares the exact same frozen FineWeb-Edu 100M shard, tokenizer, `seq_len=512`, ~13.2M active parameters/token budget, and apples-to-apples validation contract (`targets[:, 256:]`, constant `val_loss / val_bpb = 2.68387`).

![Tier-1 Evolution Ladder](assets/01_tier1_evolution_ladder.png)

## Available Checkpoints

> **Apples-to-apples note:** Compare `v2_2019_gpt2_fp16` vs. `v6c_2026_frontier_moe_fp16` for the **50M-token** architecture/optimizer leap (`1.7648 -> 1.4355 val_bpb`). Use `t2_v6b_2026_muon_fp16` for the **200M-token** highest-quality dense champion (`1.2978 val_bpb`).

| SafeTensors File | Architecture | Total (Active) Params | KV Cache | Budget | Best `val_bpb` |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `v2_2019_gpt2_fp16.safetensors` | `v2_2019_gpt2` (2019 GPT-2 Pre-LN) | 13.29M (13.29M) | 1.0x | 50M | 1.7648 |
| `v6c_2026_frontier_moe_fp16.safetensors` | `v6c_2026_deepseek_qknorm` (MLA + MoE + QK-Norm + Muon) | 30.75M (13.20M) | **6.4x** | 50M | 1.4355 |
| `t2_v6b_2026_muon_fp16.safetensors` | `v6a_2025_qknorm` (Dense QK-Norm + Muon) | 13.17M (13.17M) | 1.0x | 200M | **1.2978** |

Legacy `.pt` files remain available for backwards compatibility, but **`.safetensors` is recommended** for zero-pickle safety and fast loading.

![Tier-2 Chinchilla Crossover](assets/03_tier2_chinchilla_crossover.png)

## Quick Usage (CPU or GPU)

```bash
git clone https://github.com/arsinghin/llm-evolution.git
cd llm-evolution

# Sample directly from Hugging Face Hub (auto-downloads .safetensors + tokenizer.json)
uv run --extra cpu --with huggingface_hub --with safetensors --with tokenizers \
  python scripts/sample.py \
  --model v6a_2025_qknorm \
  --hf-repo arsinghin/llm-evolution-checkpoints \
  --hf-file t2_v6b_2026_muon_fp16.safetensors \
  --prompt "In modern neural networks, attention mechanisms" \
  --max-new-tokens 80 --temperature 0.8 --top-k 40 --seed 42
```

## Unedited Side-by-Side Completions

*Prompt:* `"In modern neural networks, attention mechanisms"` (`temperature=0.8, top_k=40, seed=42`)

* **2019 GPT-2 (`v2`, 50M, `1.7648 bpb`):** *"In modern neural networks, attention mechanisms and environmental processes. The data has been used for the current data and, in which these technologies are designed to be a small percentage of data... The data of the data has a new and a lot of information."*
* **2026 Frontier MoE (`v6c`, 50M, `1.4355 bpb`):** *"In modern neural networks, attention mechanisms may be used as well. However, research has shown that a number of factors include: - A range of factors... - Critical factors of the developmental conditions of the disease."*
* **2026 Dense Muon (`t2_v6b`, 200M, `1.2978 bpb`):** *"In modern neural networks, attention mechanisms are often referred to as a neural network. The study also examined how the neural networks influence cognitive function (i.e., brain ability), and the neural network in the brain that control cognitive function..."*

## Full Paper, Code & Reproduction

* **Technical Report:** [`REPORT.md`](https://github.com/arsinghin/llm-evolution/blob/main/REPORT.md)
* **Architecture & Math Diff Guide:** [`docs/EVOLUTION_GUIDE.md`](https://github.com/arsinghin/llm-evolution/blob/main/docs/EVOLUTION_GUIDE.md)
* **Reproduction & Kaggle T4 Runner:** [`REPRODUCE.md`](https://github.com/arsinghin/llm-evolution/blob/main/REPRODUCE.md)
"""


def pt_to_safetensors(pt_path: Path, out_path: Path, metadata: dict[str, str]) -> float:
    payload = torch.load(pt_path, map_location="cpu", weights_only=False)
    if isinstance(payload, dict):
        state = (
            payload.get("model")
            or payload.get("model_state_dict")
            or payload.get("state_dict")
            or payload
        )
    else:
        state = payload

    # Clone tensors so tied weights (tok_emb.weight / lm_head.weight) have independent storage for safetensors
    tensors: dict[str, torch.Tensor] = {}
    for k, v in state.items():
        clean_k = k.removeprefix("_orig_mod.")
        t = v.detach().cpu().contiguous()
        if torch.is_floating_point(t):
            t = t.to(dtype=torch.float16)
        tensors[clean_k] = t.clone()

    save_file(tensors, str(out_path), metadata=metadata)
    return out_path.stat().st_size / (1024 ** 2)


def main():
    p = argparse.ArgumentParser(description="Convert HF .pt checkpoints to .safetensors and update Model Card.")
    p.add_argument("--repo-id", type=str, default="arsinghin/llm-evolution-checkpoints")
    p.add_argument("--work-dir", type=Path, default=Path("hf_export"))
    p.add_argument("--no-upload", action="store_true", help="Convert locally without uploading to HF Hub")
    args = p.parse_args()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    api = HfApi()

    uploaded_files: list[tuple[Path, str]] = []

    for item in CHECKPOINTS:
        stem = item["stem"]
        pt_file = f"{stem}.pt"
        st_file = f"{stem}.safetensors"
        print(f"Downloading {pt_file} from {args.repo_id}...")
        local_pt = Path(hf_hub_download(repo_id=args.repo_id, filename=pt_file))

        out_st = args.work_dir / st_file
        meta = {
            "format": "pt",
            "arch": item["arch"],
            "dtype": "float16",
            "budget_tokens": item["budget_tokens"],
            "val_bpb": item["val_bpb"],
            "source_repo": "https://github.com/arsinghin/llm-evolution",
        }
        size_mb = pt_to_safetensors(local_pt, out_st, metadata=meta)
        print(f"  -> Converted {out_st.name} ({size_mb:.1f} MB)")
        uploaded_files.append((out_st, st_file))

    readme_path = args.work_dir / "README.md"
    readme_path.write_text(MODEL_CARD, encoding="utf-8")
    uploaded_files.append((readme_path, "README.md"))

    for local_rel, remote_rel in FIGURES:
        fig_path = Path(local_rel)
        if fig_path.exists():
            uploaded_files.append((fig_path, remote_rel))
        else:
            print(f"Warning: figure not found at {fig_path}, skipping.")

    if args.no_upload:
        print("Local conversion complete (--no-upload set).")
        return

    for local_path, remote_path in uploaded_files:
        api.upload_file(
            path_or_fileobj=str(local_path),
            path_in_repo=remote_path,
            repo_id=args.repo_id,
            repo_type="model",
        )
        print(f"Uploaded {remote_path} -> https://huggingface.co/{args.repo_id}")

    print(f"\nDone! Inspect your upgraded Model Card & SafeTensors at https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
