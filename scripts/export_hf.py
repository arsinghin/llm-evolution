"""Strip optimizer states, export compact fp16 SafeTensors weights, and upload to Hugging Face Hub."""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file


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

    # Clone tensors so tied weights (tok_emb.weight / lm_head.weight) have independent storage for safetensors
    out: dict[str, torch.Tensor] = {}
    for k, v in state.items():
        clean_k = k.removeprefix("_orig_mod.")
        t = v.detach().cpu().contiguous()
        if torch.is_floating_point(t):
            t = t.to(dtype=torch.float16)
        out[clean_k] = t.clone()
    return out


def main():
    p = argparse.ArgumentParser(
        description="Export compact fp16 SafeTensors checkpoint and upload to Hugging Face Hub."
    )
    p.add_argument("--repo-id", type=str, default="arsinghin/llm-evolution-checkpoints")
    p.add_argument("--ckpt", type=Path, required=True, help="Input training checkpoint (.pt)")
    p.add_argument("--name", type=str, required=True, help="Output stem on HF Hub")
    p.add_argument("--model", type=str, required=True, help="Model module name")
    p.add_argument("--tokenizer", type=Path, default=None, help="Optional path to shared tokenizer.json")
    p.add_argument("--out-dir", type=Path, default=Path("hf_export"))
    p.add_argument("--no-upload", action="store_true", help="Only write stripped fp16 SafeTensors locally")
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    weights = extract_fp16_weights(args.ckpt)

    out_st = args.out_dir / f"{args.name}.safetensors"
    save_file(
        weights,
        str(out_st),
        metadata={
            "format": "pt",
            "arch": args.model,
            "dtype": "float16",
            "source_repo": "https://github.com/arsinghin/llm-evolution",
        },
    )
    size_mb = out_st.stat().st_size / (1024 ** 2)
    print(f"Exported {out_st} ({size_mb:.1f} MB, {len(weights)} tensors)")

    meta_path = args.out_dir / f"{args.name}.json"
    meta_path.write_text(
        json.dumps(
            {
                "name": args.name,
                "model": args.model,
                "format": "safetensors",
                "dtype": "float16",
                "size_mb": round(size_mb, 2),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    if args.no_upload:
        return

    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=args.repo_id, repo_type="model", exist_ok=True)
    for local_file, path_in_repo in [
        (out_st, out_st.name),
        (meta_path, meta_path.name),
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
