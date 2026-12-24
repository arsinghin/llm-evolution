"""Strip optimizer states, export compact fp16 weights, and upload to Hugging Face Hub.

Example (run locally or at the end of a Kaggle T4 session):
  export HF_TOKEN="hf_..."
  python scripts/export_hf.py \
    --repo-id arsinghin/llm-evolution-checkpoints \
    --ckpt /kaggle/working/llm-evolution-runs/v6c_2026_frontier_moe_fp16/latest.pt \
    --name v6c_2026_frontier_moe_fp16 \
    --model v6c_2026_deepseek_qknorm \
    --tokenizer /tmp/data/frozen_fineweb_edu_100m/tokenizer.json
"""

import argparse
import json
from pathlib import Path

import torch


MODEL_CARD = """---
license: mit
tags:
  - pytorch
  - llm
  - transformer
  - deepseek-mla
  - mixture-of-experts
  - muon
  - fineweb-edu
---

# llm-evolution Checkpoints (2017 -> 2026)

Compact `fp16` inference weights and shared 8,192-vocab BPE tokenizer from the [`arsinghin/llm-evolution`](https://github.com/arsinghin/llm-evolution) controlled ablation study (21 training runs, 1.65B tokens on a single NVIDIA Tesla T4).

## Quick Usage

```bash
git clone https://github.com/arsinghin/llm-evolution.git
cd llm-evolution

# Sample directly from Hugging Face Hub (auto-downloads weights + tokenizer.json)
uv run --extra cpu --with huggingface_hub --with tokenizers python scripts/sample.py \
  --model v6a_2025_qknorm \
  --hf-repo arsinghin/llm-evolution-checkpoints \
  --hf-file t2_v6b_2026_muon_fp16.pt \
  --prompt "In modern neural networks, attention mechanisms" \
  --max-new-tokens 128 --temperature 0.8 --top-k 40
```

See the full technical report in [`REPORT.md`](https://github.com/arsinghin/llm-evolution/blob/main/REPORT.md).
"""


def extract_fp16_weights(ckpt_path: Path) -> dict[str, torch.Tensor]:
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(payload, dict):
        state = (
            payload.get("model")
            or payload.get("model_state_dict")
            or payload.get("state_dict")
            or payload
        )
    else:
        state = payload

    out: dict[str, torch.Tensor] = {}
    for k, v in state.items():
        clean_k = k.removeprefix("_orig_mod.")
        if torch.is_floating_point(v):
            out[clean_k] = v.detach().to(dtype=torch.float16).cpu()
        else:
            out[clean_k] = v.detach().cpu()
    return out


def main():
    p = argparse.ArgumentParser(
        description="Export compact fp16 checkpoint and upload to Hugging Face Hub."
    )
    p.add_argument("--repo-id", type=str, default="arsinghin/llm-evolution-checkpoints")
    p.add_argument("--ckpt", type=Path, required=True, help="Input training checkpoint (.pt)")
    p.add_argument("--name", type=str, required=True, help="Output stem on HF Hub")
    p.add_argument("--model", type=str, required=True, help="Model module name")
    p.add_argument("--tokenizer", type=Path, default=None, help="Optional path to shared tokenizer.json")
    p.add_argument("--out-dir", type=Path, default=Path("hf_export"))
    p.add_argument("--no-upload", action="store_true", help="Only write stripped fp16 weights locally")
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    weights = extract_fp16_weights(args.ckpt)

    out_pt = args.out_dir / f"{args.name}.pt"
    torch.save({"model": weights, "arch": args.model, "dtype": "float16"}, out_pt)
    size_mb = out_pt.stat().st_size / (1024 ** 2)
    print(f"Exported {out_pt} ({size_mb:.1f} MB, {len(weights)} tensors)")

    meta_path = args.out_dir / f"{args.name}.json"
    meta_path.write_text(
        json.dumps(
            {
                "name": args.name,
                "model": args.model,
                "dtype": "float16",
                "size_mb": round(size_mb, 2),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    readme_path = args.out_dir / "README.md"
    readme_path.write_text(MODEL_CARD, encoding="utf-8")

    if args.no_upload:
        return

    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=args.repo_id, repo_type="model", exist_ok=True)
    for local_file, path_in_repo in [
        (out_pt, out_pt.name),
        (meta_path, meta_path.name),
        (readme_path, "README.md"),
    ]:
        api.upload_file(
            path_or_fileobj=str(local_file),
            path_in_repo=path_in_repo,
            repo_id=args.repo_id,
            repo_type="model",
        )
        print(f"Uploaded {path_in_repo} -> https://huggingface.co/{args.repo_id}")

    if args.tokenizer is not None and args.tokenizer.exists():
        api.upload_file(
            path_or_fileobj=str(args.tokenizer),
            path_in_repo="tokenizer.json",
            repo_id=args.repo_id,
            repo_type="model",
        )
        print(f"Uploaded tokenizer.json -> https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
