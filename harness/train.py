import argparse
import importlib
import json
import math
import os
import sys
import time
from contextlib import nullcontext

import torch

# Ensure repo root is importable when running `python harness/train.py`
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from harness.dataset import FrozenTokenDataset
from harness.metrics import (
    count_parameters,
    get_peak_vram_mb,
    log_to_leaderboard,
    nats_to_bpb,
)


def parse_args():
    p = argparse.ArgumentParser(description="Unified llm-evolution benchmark trainer")
    p.add_argument("--model", type=str, required=True, help="Folder name under models/ (e.g. v1_2017_vaswani)")
    p.add_argument("--run-name", type=str, default=None, help="Label logged to leaderboard.csv (defaults to --model)")
    p.add_argument("--data-dir", type=str, default="data/frozen_fineweb_edu_100m")
    p.add_argument("--ckpt-dir", type=str, default="checkpoints/run")
    p.add_argument("--leaderboard", type=str, default="results/leaderboard.csv")
    p.add_argument("--budget-tokens", type=int, default=50_000_000)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--eval-prefix-len", type=int, default=256, help="Ignore first N tokens during val_bpb for fair Enc-Dec vs Dec-Only comparison")
    p.add_argument("--micro-batch-size", type=int, default=16)
    p.add_argument("--grad-accum-steps", type=int, default=4, help="Effective batch = micro_batch * grad_accum * seq_len (16*4*512 = 32,768)")
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--min-lr", type=float, default=6e-5)
    p.add_argument("--warmup-steps", type=int, default=150)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--eval-batches", type=int, default=32)
    p.add_argument("--ckpt-every", type=int, default=500)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--resume", type=str, default="auto", choices=["auto", "none"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dtype", type=str, default="auto", choices=["auto", "bf16", "fp16"], help="CUDA autocast dtype (auto, bf16, or fp16)")
    p.add_argument("--optimizer", type=str, default="adamw", choices=["adamw", "muon"], help="Optimizer: adamw or muon (Muon+AuxAdam)")
    p.add_argument("--muon-lr", type=float, default=0.02, help="Peak LR for 2D hidden weights when --optimizer muon")
    return p.parse_args()


def get_lr(step: int, max_steps: int, warmup_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    if step >= max_steps:
        return min_lr
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (max_lr - min_lr)


@torch.no_grad()
def evaluate(model, dataset, args, device, amp_ctx) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    for i in range(args.eval_batches):
        x, y = dataset.get_val_batch(args.micro_batch_size, i, device)
        with amp_ctx:
            _, loss = model(x, targets=y, eval_prefix_len=args.eval_prefix_len)
        total_loss += float(loss.item())
    model.train()
    avg_loss = total_loss / args.eval_batches
    return avg_loss, nats_to_bpb(avg_loss, dataset.bytes_per_token)


def save_checkpoint(path: str, state: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = path + ".tmp"
    torch.save(state, tmp_path)
    os.replace(tmp_path, path)  # Atomic write prevents corruption on disconnect


def main():
    args = parse_args()
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"

    # Precision selection: explicit --dtype overrides auto detection
    use_amp = device.type == "cuda"
    if args.dtype == "fp16":
        use_bf16 = False
    elif args.dtype == "bf16":
        use_bf16 = use_amp
    else:
        use_bf16 = use_amp and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    amp_ctx = torch.amp.autocast(device_type="cuda", dtype=amp_dtype) if use_amp else nullcontext()
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and not use_bf16))

    dataset = FrozenTokenDataset(args.data_dir, seq_len=args.seq_len, seed=args.seed)

    # Dynamically import models/<args.model>/model.py
    model_mod = importlib.import_module(f"models.{args.model}.model")
    model = model_mod.build_model(vocab_size=dataset.vocab_size, seq_len=args.seq_len).to(device)
    total_params, _ = count_parameters(model)

    tokens_per_step = args.micro_batch_size * args.grad_accum_steps * args.seq_len
    max_steps = max(1, args.budget_tokens // tokens_per_step)

    # Separate weight decay (apply to 2D+ weights only, never biases or LayerNorm)
    decay_params = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    nodecay_params = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    if args.optimizer == "muon":
        from harness.muon import build_muon_optimizer
        optimizer = build_muon_optimizer(
            model,
            adam_lr=args.lr,
            muon_lr=args.muon_lr,
            weight_decay=args.weight_decay,
        )
    else:
        optimizer = torch.optim.AdamW(
            [
                {"params": decay_params, "weight_decay": args.weight_decay},
                {"params": nodecay_params, "weight_decay": 0.0},
            ],
            lr=args.lr,
            betas=(0.9, 0.95),
            eps=1e-8,
        )

    os.makedirs(args.ckpt_dir, exist_ok=True)
    latest_ckpt = os.path.join(args.ckpt_dir, "latest.pt")
    best_ckpt = os.path.join(args.ckpt_dir, "best.pt")
    metrics_log = os.path.join(args.ckpt_dir, "metrics.jsonl")

    start_step = 0
    best_val_bpb = float("inf")
    total_elapsed = 0.0

    if args.resume == "auto" and os.path.exists(latest_ckpt):
        print(f"Resuming from checkpoint: {latest_ckpt}")
        ckpt = torch.load(latest_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if "scaler" in ckpt and scaler.is_enabled():
            scaler.load_state_dict(ckpt["scaler"])
        start_step = ckpt["step"] + 1
        best_val_bpb = ckpt["best_val_bpb"]
        total_elapsed = ckpt.get("total_elapsed", 0.0)
        print(f"Resumed at step {start_step}/{max_steps} | best_val_bpb={best_val_bpb:.4f}")

    run_name = args.run_name or args.model

    print(
        f"Run: {run_name} ({args.model}) | Params: {total_params:,} | Device: {device_name} | "
        f"AMP: {amp_dtype if use_amp else 'fp32'} | Steps: {max_steps:,} ({tokens_per_step:,} tok/step)"
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model.train()
    t0 = time.perf_counter()
    final_val_bpb = best_val_bpb

    for step in range(start_step, max_steps):
        lr = get_lr(step, max_steps, args.warmup_steps, args.lr, args.min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr * pg.get("lr_scale", 1.0)

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0

        for micro in range(args.grad_accum_steps):
            x, y = dataset.get_train_batch(args.micro_batch_size, step, micro, device)
            with amp_ctx:
                _, loss = model(x, targets=y, eval_prefix_len=args.eval_prefix_len)
                loss = loss / args.grad_accum_steps
            scaler.scale(loss).backward()
            step_loss += float(loss.item())

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()

        is_last = (step == max_steps - 1)
        if step % args.log_every == 0 or is_last:
            dt = time.perf_counter() - t0
            steps_done = (step - start_step + 1)
            tok_sec = (steps_done * tokens_per_step) / max(dt, 1e-6)
            print(
                f"step {step:5d}/{max_steps} | loss {step_loss:.4f} | "
                f"lr {lr:.2e} | {tok_sec:,.0f} tok/s | vram {get_peak_vram_mb(device):.0f} MB"
            )

        if (step > 0 and step % args.eval_every == 0) or is_last:
            val_loss, val_bpb = evaluate(model, dataset, args, device, amp_ctx)
            final_val_bpb = val_bpb
            print(f"  [EVAL] step {step:5d} | val_loss {val_loss:.4f} | val_bpb {val_bpb:.4f}")

            eval_record = {
                "step": step,
                "tokens_seen": (step + 1) * tokens_per_step,
                "train_loss": round(step_loss, 5),
                "val_loss": round(val_loss, 5),
                "val_bpb": round(val_bpb, 5),
                "lr": lr,
            }
            if hasattr(model, "get_router_stats"):
                rstats = model.get_router_stats(reset=True)
                if rstats:
                    eval_record["router"] = rstats
                    print(
                        f"  [MOE]  step {step:5d} | load min={rstats['min_load_pct']:.1f}% "
                        f"max={rstats['max_load_pct']:.1f}% (ideal {rstats['ideal_load_pct']:.1f}%) | "
                        f"norm_H={rstats['norm_entropy']:.4f} | max|bias|={rstats['max_abs_bias']:.4f}"
                    )
            with open(metrics_log, "a") as f:
                f.write(json.dumps(eval_record) + "\n")

            if val_bpb < best_val_bpb:
                best_val_bpb = val_bpb
                save_checkpoint(best_ckpt, {
                    "model": model.state_dict(),
                    "step": step,
                    "best_val_bpb": best_val_bpb,
                })

        if (step > 0 and step % args.ckpt_every == 0) or is_last:
            elapsed_now = total_elapsed + (time.perf_counter() - t0)
            save_checkpoint(latest_ckpt, {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "step": step,
                "best_val_bpb": best_val_bpb,
                "total_elapsed": elapsed_now,
            })

    total_time = total_elapsed + (time.perf_counter() - t0)
    avg_tok_sec = (max_steps * tokens_per_step) / max(total_time, 1e-6)
    peak_vram = get_peak_vram_mb(device)

    log_to_leaderboard(args.leaderboard, {
        "model": run_name,
        "params_total": total_params,
        "budget_tokens": max_steps * tokens_per_step,
        "seq_len": args.seq_len,
        "steps": max_steps,
        "best_val_bpb": round(best_val_bpb, 4),
        "final_val_bpb": round(final_val_bpb, 4),
        "avg_tokens_per_sec": round(avg_tok_sec, 1),
        "peak_vram_mb": round(peak_vram, 1),
        "device": device_name,
    })
    print(f"\nRun complete! Best val_bpb: {best_val_bpb:.4f} | Logged to {args.leaderboard}")


if __name__ == "__main__":
    main()
