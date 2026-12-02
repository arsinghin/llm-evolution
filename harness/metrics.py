import csv
import math
import os
import torch


def nats_to_bpb(loss_nats: float, bytes_per_token: float) -> float:
    """Convert cross-entropy loss (nats/token) to vocabulary-invariant bits-per-byte."""
    return loss_nats / (math.log(2.0) * bytes_per_token)


def count_parameters(model: torch.nn.Module) -> tuple[int, int]:
    """Returns (total_params, trainable_params)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def get_peak_vram_mb(device: torch.device) -> float:
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    return 0.0


LEADERBOARD_FIELDS = [
    "model",
    "params_total",
    "budget_tokens",
    "seq_len",
    "steps",
    "best_val_bpb",
    "final_val_bpb",
    "avg_tokens_per_sec",
    "peak_vram_mb",
    "device",
]


def log_to_leaderboard(csv_path: str, row: dict) -> None:
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    file_exists = os.path.exists(csv_path) and os.path.getsize(csv_path) > 0
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LEADERBOARD_FIELDS)
        if not file_exists:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in LEADERBOARD_FIELDS})
