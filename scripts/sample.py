"""Generate text from any trained llm-evolution decoder checkpoint (v2-v6c).

Supports both SafeTensors (.safetensors, recommended) and legacy PyTorch (.pt) checkpoints,
loaded either locally (--ckpt) or directly from Hugging Face Hub (--hf-repo / --hf-file).

Example:
  uv run --extra cpu --with huggingface_hub --with safetensors --with tokenizers \
    python scripts/sample.py \
    --model v6a_2025_qknorm \
    --hf-repo arsinghin/llm-evolution-checkpoints \
    --hf-file t2_v6b_2026_muon_fp16.safetensors \
    --prompt "In modern neural networks, attention mechanisms" \
    --max-new-tokens 80 --temperature 0.8 --top-k 40 --seed 42
"""

import argparse
import importlib
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@torch.no_grad()
def generate_tokens(
    model: torch.nn.Module,
    idx: torch.Tensor,
    max_new_tokens: int,
    seq_len: int = 512,
    temperature: float = 0.8,
    top_k: int | None = 40,
    top_p: float = 0.95,
) -> torch.Tensor:
    """Autoregressively sample `max_new_tokens` given prompt token IDs `idx` of shape (B, T)."""
    model.eval()
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -seq_len:]
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :]

        if temperature <= 0.0:
            next_tok = torch.argmax(logits, dim=-1, keepdim=True)
        else:
            logits = logits / temperature
            if top_k is not None and top_k > 0:
                k = min(top_k, logits.size(-1))
                v, _ = torch.topk(logits, k)
                logits = logits.masked_fill(logits < v[:, [-1]], float("-inf"))

            probs = F.softmax(logits, dim=-1)

            if 0.0 < top_p < 1.0:
                sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
                cum_probs = torch.cumsum(sorted_probs, dim=-1)
                mask = (cum_probs - sorted_probs) > top_p
                sorted_probs = sorted_probs.masked_fill(mask, 0.0)
                sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                sampled = torch.multinomial(sorted_probs, num_samples=1)
                next_tok = sorted_idx.gather(-1, sampled)
            else:
                next_tok = torch.multinomial(probs, num_samples=1)

        idx = torch.cat([idx, next_tok], dim=1)
    return idx


def load_checkpoint(model: torch.nn.Module, ckpt_path: Path, device: torch.device) -> None:
    if ckpt_path.suffix == ".safetensors":
        from safetensors.torch import load_file

        state = load_file(str(ckpt_path), device=str(device))
    else:
        payload = torch.load(ckpt_path, map_location=device, weights_only=False)
        if isinstance(payload, dict):
            state = (
                payload.get("model")
                or payload.get("model_state_dict")
                or payload.get("state_dict")
                or payload
            )
        else:
            state = payload

    cleaned = {k.removeprefix("_orig_mod."): v for k, v in state.items()}
    model.load_state_dict(cleaned, strict=True)
    if device.type == "cpu":
        model.float()


def main():
    p = argparse.ArgumentParser(description="Sample text from an llm-evolution decoder checkpoint.")
    p.add_argument(
        "--model",
        type=str,
        required=True,
        help="Model module name (e.g. v6a_2025_qknorm, v6c_2026_deepseek_qknorm)",
    )
    p.add_argument(
        "--ckpt",
        type=Path,
        default=None,
        help="Path to .safetensors or .pt checkpoint (omit with --random-init for dry run)",
    )
    p.add_argument(
        "--hf-repo",
        type=str,
        default=None,
        help="Hugging Face Hub repo ID (e.g. arsinghin/llm-evolution-checkpoints)",
    )
    p.add_argument(
        "--hf-file",
        type=str,
        default=None,
        help="Checkpoint filename inside --hf-repo (e.g. t2_v6b_2026_muon_fp16.safetensors)",
    )
    p.add_argument("--random-init", action="store_true", help="Skip checkpoint loading and sample from random weights")
    p.add_argument("--tokenizer", type=Path, default=Path("data/frozen_fineweb_edu_100m/tokenizer.json"))
    p.add_argument("--prompt", type=str, default="In modern neural networks,")
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--vocab-size", type=int, default=8192)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    if args.model == "v1_2017_vaswani":
        raise SystemExit("v1_2017_vaswani is an Encoder-Decoder Prefix-LM; use decoder-only models (v2-v6c) with sample.py.")

    if args.hf_repo is not None:
        if not args.hf_file:
            raise SystemExit("Provide --hf-file <filename.safetensors> when using --hf-repo.")
        from huggingface_hub import hf_hub_download

        args.ckpt = Path(hf_hub_download(repo_id=args.hf_repo, filename=args.hf_file))
        if not args.tokenizer.exists():
            args.tokenizer = Path(hf_hub_download(repo_id=args.hf_repo, filename="tokenizer.json"))

    if args.ckpt is None and not args.random_init:
        raise SystemExit("Provide --ckpt <path/to/checkpoint>, --hf-repo/--hf-file, or --random-init.")

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mod = importlib.import_module(f"models.{args.model}.model")
    model = mod.build_model(vocab_size=args.vocab_size, seq_len=args.seq_len).to(device)
    if args.ckpt is not None:
        load_checkpoint(model, args.ckpt, device)
    model.eval()

    if args.tokenizer.exists():
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(args.tokenizer))
        prompt_ids = tok.encode(args.prompt).ids
        if not prompt_ids:
            prompt_ids = [0]
        idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        out = generate_tokens(
            model,
            idx,
            max_new_tokens=args.max_new_tokens,
            seq_len=args.seq_len,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
        )
        print(tok.decode(out[0].tolist()))
    else:
        if not args.random_init:
            raise SystemExit(
                f"Tokenizer not found at {args.tokenizer}. Pass --tokenizer <path/to/tokenizer.json>."
            )
        idx = torch.randint(0, args.vocab_size, (1, 8), device=device)
        out = generate_tokens(model, idx, max_new_tokens=args.max_new_tokens, seq_len=args.seq_len)
        print("Generated token IDs (no tokenizer found):", out[0].tolist())


if __name__ == "__main__":
    main()
