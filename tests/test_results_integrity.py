"""Audit raw CSV/JSONL benchmark artifacts for zero copy-paste drift."""

import csv
import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "results"


def _read_csv(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _read_jsonl(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def test_leaderboards_match_raw_jsonl_logs():
    checked = 0
    for csv_name in ("leaderboard.csv", "leaderboard_tier2.csv"):
        rows = _read_csv(RESULTS / csv_name)
        assert len(rows) >= 4
        for row in rows:
            model = row["model"]
            jsonl_path = RESULTS / f"{model}_metrics.jsonl"
            if not jsonl_path.exists():
                continue
            checked += 1
            logs = _read_jsonl(jsonl_path)
            assert len(logs) >= 7, f"{jsonl_path.name} has fewer than 7 eval points"

            final_bpb = logs[-1]["val_bpb"]
            best_bpb = min(entry["val_bpb"] for entry in logs)
            assert abs(float(row["final_val_bpb"]) - final_bpb) < 1e-4, f"Drift in {model} final_val_bpb"
            assert abs(float(row["best_val_bpb"]) - best_bpb) < 1e-4, f"Drift in {model} best_val_bpb"

            # Verify identical frozen validation byte-to-token conversion factor
            for entry in logs:
                ratio = entry["val_loss"] / entry["val_bpb"]
                assert abs(ratio - 2.68387) < 0.002, f"Unexpected loss/bpb ratio {ratio:.5f} in {model}"

    assert checked >= 14, f"Expected at least 14 verified JSONL logs, found {checked}"


def test_inference_kv_bench_compression_ratios():
    rows = _read_csv(RESULTS / "inference_kv_bench.csv")
    at_128_8k = {
        r["arch"]: float(r["actual_kv_mb"])
        for r in rows
        if int(r["batch_size"]) == 128 and int(r["ctx_len"]) == 8192 and r["status"] == "OK"
    }
    assert set(at_128_8k) == {"v4a_mha", "v4b_gqa", "v5b_mla"}
    assert abs((at_128_8k["v4a_mha"] / at_128_8k["v4b_gqa"]) - 4.0) < 1e-3
    assert abs((at_128_8k["v4a_mha"] / at_128_8k["v5b_mla"]) - 6.4) < 1e-3
