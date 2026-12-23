"""Generate publication-grade light-mode editorial figures from benchmark results.

Reads directly from results/*.csv and results/*.jsonl and writes 300 DPI PNG + SVG
figures into docs/figures/.
"""

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Light-mode editorial palette: dark charcoal ink on warm off-white paper
BG = "#FAF9F6"
INK = "#1C1C1C"
MUTED = "#6B6860"
GRID = "#E3DFD7"
ACCENTS = {
    "slate": "#2C4B6E",
    "teal": "#2F6F6D",
    "terracotta": "#B8523A",
    "ochre": "#B8862D",
    "burgundy": "#7C2D3E",
    "sage": "#4E7A5B",
    "charcoal": "#3B3A36",
    "stone": "#9A958A",
}


def setup_style():
    mpl.rcParams.update({
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "savefig.facecolor": BG,
        "savefig.edgecolor": BG,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": "#CFCAC0",
        "axes.linewidth": 0.9,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "font.family": "DejaVu Sans",
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.7,
        "grid.linestyle": "-",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": True,
        "legend.facecolor": BG,
        "legend.edgecolor": GRID,
        "legend.fontsize": 9,
    })


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def save_fig(fig: plt.Figure, out_dir: Path, stem: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.22)
    fig.savefig(out_dir / f"{stem}.svg", bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    print(f"Wrote {out_dir / stem}.{{png,svg}}")


def fig01_tier1_ladder(results_dir: Path, out_dir: Path):
    df = pd.read_csv(results_dir / "leaderboard.csv")
    df = df.drop_duplicates(subset=["model"], keep="last").set_index("model")

    seed_models = [
        "v4a_2024_flash_fused_fp16",
        "v4a_2024_flash_fused_fp16_seed1337",
        "v4a_2024_flash_fused_fp16_seed2025",
    ]
    seed_vals = [float(df.loc[m, "best_val_bpb"]) for m in seed_models if m in df.index]
    sigma = float(np.std(seed_vals, ddof=1)) if len(seed_vals) >= 2 else 0.0

    order = [
        ("v1_2017_vaswani", "v1 · 2017 Vaswani (lr=6e-4, w=150)", ACCENTS["stone"]),
        ("v1b_2017_vaswani_warmup500", "v1b · 2017 Vaswani (lr=3e-4, w=500)", ACCENTS["stone"]),
        ("v2_2019_gpt2", "v2 · 2019 GPT-2 Pre-LN Decoder", ACCENTS["charcoal"]),
        ("v3a_2021_rope", "v3a · 2021 +RoPE", ACCENTS["slate"]),
        ("v3b_2022_rmsnorm", "v3b · 2022 +RMSNorm (unfused)", ACCENTS["slate"]),
        ("v3c_2023_swiglu", "v3c · 2023 +SwiGLU (bias-free)", ACCENTS["slate"]),
        ("v4a_2024_flash_fused_fp16", "v4a · 2024 +SDPA & Fused Norm (fp16)", ACCENTS["teal"]),
        ("v4b_2024_gqa", "v4b · 2024 +GQA 8Q/2KV (4.0x KV)", ACCENTS["teal"]),
        ("v5b_2025_mla", "v5b · 2025 +MLA (6.4x KV)", ACCENTS["ochre"]),
        ("v5c_2025_deepseek_v3_fp16", "v5c · 2025 DeepSeek-V3 (MLA+MoE)*", ACCENTS["ochre"]),
        ("v5a_2025_moe", "v5a · 2025 Sparse MoE (GQA)*", ACCENTS["ochre"]),
        ("v6a_2025_qknorm_fp16", "v6a · 2025 +QK-Norm (fp16)", ACCENTS["terracotta"]),
        ("v6b_2026_muon_fp16", "v6b · 2026 +Muon Optimizer (fp16)", ACCENTS["burgundy"]),
        ("v6c_2026_frontier_moe_fp16", "v6c · 2026 Frontier (MLA+MoE+QK+Muon)*", "#4A1525"),
    ]
    rows = [(m, lbl, col, float(df.loc[m, "best_val_bpb"])) for m, lbl, col in order if m in df.index]

    fig, ax = plt.subplots(figsize=(10.5, 6.8))
    y = np.arange(len(rows))[::-1]
    vals = [r[3] for r in rows]
    labels = [r[1] for r in rows]
    colors = [r[2] for r in rows]

    ax.barh(y, vals, color=colors, height=0.64, edgecolor=INK, linewidth=0.45, alpha=0.92, zorder=3)
    for yi, (m, _, _, v) in zip(y, rows):
        if m == "v4a_2024_flash_fused_fp16" and sigma > 0:
            ax.errorbar(v, yi, xerr=sigma, fmt="none", ecolor=INK, elinewidth=1.4, capsize=4, zorder=4)
        ax.text(v + 0.025, yi, f"{v:.4f}", va="center", ha="left", fontsize=9, fontweight="bold", color=INK)

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(0, 3.05)
    ax.set_xlabel("Best Validation Bits-per-Byte (val_bpb, lower is better)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Nine Years of LLM Architecture & Optimizer Evolution (50M Tokens)", loc="left", pad=22)
    subtitle = (
        f"Tesla T4 · Frozen FineWeb-Edu 100M shard · ~13.2M active params/token "
        f"(*MoE: 30.75M total) · Error bar: ±{sigma:.4f} (3-seed σ)"
    )
    ax.text(0.0, 1.018, subtitle, transform=ax.transAxes, fontsize=8.8, color=MUTED)
    save_fig(fig, out_dir, "01_tier1_evolution_ladder")


def fig02_tier1_curves(results_dir: Path, out_dir: Path):
    specs = [
        ("v2_2019_gpt2", "v2 · GPT-2 (2019)", ACCENTS["stone"], "--"),
        ("v3a_2021_rope", "v3a · +RoPE (2021)", ACCENTS["slate"], "-"),
        ("v3c_2023_swiglu", "v3c · +SwiGLU (2023)", ACCENTS["teal"], "-"),
        ("v4a_2024_flash_fused_fp16", "v4a · SDPA fp16 (2024)", ACCENTS["sage"], "-"),
        ("v5a_2025_moe", "v5a · MoE GQA (2025)", ACCENTS["ochre"], "-."),
        ("v6a_2025_qknorm_fp16", "v6a · QK-Norm (2025)", ACCENTS["terracotta"], "-"),
        ("v6b_2026_muon_fp16", "v6b · QK-Norm+Muon (2026)", ACCENTS["burgundy"], "-"),
        ("v6c_2026_frontier_moe_fp16", "v6c · MLA+MoE+QK+Muon (2026)", "#4A1525", "-"),
    ]
    fig, ax = plt.subplots(figsize=(10.2, 5.8))
    for stem, label, color, ls in specs:
        p = results_dir / f"{stem}_metrics.jsonl"
        if not p.exists():
            continue
        data = load_jsonl(p)
        tok_m = [d["tokens_seen"] / 1e6 for d in data]
        bpb = [d["val_bpb"] for d in data]
        ax.plot(tok_m, bpb, label=label, color=color, linestyle=ls, linewidth=2.1, marker="o", markersize=3.8)
        y_off = 0.008 if stem == "v3c_2023_swiglu" else (-0.008 if stem == "v4a_2024_flash_fused_fp16" else 0.0)
        ax.text(tok_m[-1] + 0.55, bpb[-1] + y_off, f"{bpb[-1]:.3f}", va="center", ha="left", fontsize=8.0, color=color, fontweight="bold")

    ax.set_xlim(6, 55.5)
    ax.set_ylim(1.38, 2.30)
    ax.set_xlabel("Tokens Seen (Millions)")
    ax.set_ylabel("Validation Bits-per-Byte (val_bpb)")
    ax.set_title("Tier-1 Convergence Curves (0–50M Tokens, Paired seed=42)", loc="left", pad=20)
    ax.text(0.0, 1.018, "Muon surpasses v5a MoE's final 50M-token score by ~33M tokens (~34% fewer tokens).", transform=ax.transAxes, fontsize=8.8, color=MUTED)
    ax.legend(loc="upper right", ncol=1)
    save_fig(fig, out_dir, "02_tier1_training_curves")


def fig03_tier2_chinchilla(results_dir: Path, out_dir: Path):
    specs = [
        ("t2_v2_2019_gpt2_fp16", "v2 · 2019 GPT-2 (13.3M)", ACCENTS["stone"], "--"),
        ("t2_v4a_2024_flash_fused_fp16", "v4a · 2024 SDPA Dense (13.2M)", ACCENTS["teal"], "-"),
        ("t2_v5c_2025_deepseek_v3_fp16", "v5c · 2025 DeepSeek-V3 MLA+MoE (30.7M / 13.2M act)", ACCENTS["ochre"], "-"),
        ("t2_v6b_2026_muon_fp16", "v6b · 2026 QK-Norm + Muon (13.2M)", ACCENTS["burgundy"], "-"),
    ]
    fig, ax = plt.subplots(figsize=(10.5, 6.0))
    for stem, label, color, ls in specs:
        p = results_dir / f"{stem}_metrics.jsonl"
        if not p.exists():
            continue
        data = load_jsonl(p)
        tok_m = [d["tokens_seen"] / 1e6 for d in data]
        bpb = [d["val_bpb"] for d in data]
        ax.plot(tok_m, bpb, label=label, color=color, linestyle=ls, linewidth=2.3, marker="o", markersize=4.5)
        ax.text(tok_m[-1] + 2.5, bpb[-1], f"{bpb[-1]:.4f}", va="center", ha="left", fontsize=8.6, color=color, fontweight="bold")

    ax.axvline(100.0, color=MUTED, linestyle=":", linewidth=1.2)
    ax.text(101.8, 1.78, "Epoch 1 → 2\n(100M shard)", fontsize=8.2, color=MUTED, va="top")

    ax.annotate(
        "MoE flips ahead of\ndense v4a (~98M tok)",
        xy=(98.34, 1.4042),
        xytext=(118, 1.50),
        fontsize=8.3,
        color=ACCENTS["ochre"],
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=ACCENTS["ochre"], lw=1.2),
    )
    ax.annotate(
        "Muon annealing drop\nbelow 1.30 bpb",
        xy=(199.98, 1.2978),
        xytext=(146, 1.272),
        fontsize=8.3,
        color=ACCENTS["burgundy"],
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=ACCENTS["burgundy"], lw=1.2),
    )

    ax.set_xlim(25, 224)
    ax.set_ylim(1.255, 1.84)
    ax.set_xlabel("Tokens Seen (Millions)")
    ax.set_ylabel("Validation Bits-per-Byte (val_bpb)")
    ax.set_title("Tier-2 Chinchilla Validation (200M Tokens, ~15.2 tok/active-param)", loc="left", pad=20)
    ax.text(0.0, 1.018, "All four era champions trained in native fp16 on Tesla T4 (6,103 steps, ~2.0 epochs over frozen 100M shard).", transform=ax.transAxes, fontsize=8.8, color=MUTED)
    ax.legend(loc="upper right")
    save_fig(fig, out_dir, "03_tier2_chinchilla_crossover")


def fig04_kv_cache(results_dir: Path, out_dir: Path):
    df = pd.read_csv(results_dir / "inference_kv_bench.csv")
    df["cfg"] = [
        f"B{b}·{c // 1024}K" if c >= 1024 else f"B{b}·{c}"
        for b, c in zip(df["batch_size"].tolist(), df["ctx_len"].tolist())
    ]
    cfgs = ["B16·4K", "B64·4K", "B64·8K", "B128·4K", "B128·8K", "B256·8K"]
    cfgs_set = set(cfgs)
    sub = df[[c in cfgs_set for c in df["cfg"].tolist()]].copy()

    x = np.arange(len(cfgs))
    width = 0.26
    arch_meta = [
        ("v4a_mha", "MHA (v4a · 1.0x)", ACCENTS["stone"]),
        ("v4b_gqa", "GQA (v4b · 4.0x)", ACCENTS["teal"]),
        ("v5b_mla", "MLA (v5b · 6.4x)", ACCENTS["ochre"]),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.2), gridspec_kw={"width_ratios": [1.25, 1.0]})
    for idx, (arch, label, col) in enumerate(arch_meta):
        kv_vals, oom_mask = [], []
        for c in cfgs:
            row = sub[(sub["arch"] == arch) & (sub["cfg"] == c)].iloc[0]
            if row["status"] == "OK":
                kv_vals.append(float(row["actual_kv_mb"]) / 1024.0)
                oom_mask.append(False)
            else:
                kv_vals.append(15.0)
                oom_mask.append(True)
        pos = x + (idx - 1) * width
        b = ax1.bar(pos, kv_vals, width=width, color=col, edgecolor=INK, linewidth=0.45, label=label, zorder=3)
        for rect, is_oom in zip(b, oom_mask):
            if is_oom:
                rect.set_hatch("///")
                rect.set_alpha(0.35)
                ax1.text(rect.get_x() + rect.get_width() / 2, 15.2, "OOM", ha="center", va="bottom", fontsize=7.0, color=ACCENTS["burgundy"], fontweight="bold")

    ax1.axhline(15.0, color=ACCENTS["burgundy"], linestyle="--", linewidth=1.1, label="T4 ~15 GB Limit")
    ax1.set_xticks(x)
    ax1.set_xticklabels(cfgs)
    ax1.set_ylim(0, 17.2)
    ax1.set_ylabel("Actual GPU KV-Cache Allocated (GB)")
    ax1.set_title("A. Silicon KV-Cache Footprint", loc="left", fontsize=11.5)
    ax1.grid(axis="x", visible=False)
    ax1.legend(loc="upper left", fontsize=8.2)

    b256 = df[(df["batch_size"] == 256) & (df["ctx_len"] == 8192) & (df["status"] == "OK")]
    labels_b, kv_b, ov_b = [], [], []
    for arch, nice in [("v4b_gqa", "GQA\n(B256·8K)"), ("v5b_mla", "MLA\n(B256·8K)")]:
        r = b256[b256["arch"] == arch].iloc[0]
        labels_b.append(nice)
        kv_gb = float(r["actual_kv_mb"]) / 1024.0
        ov_gb = (float(r["peak_vram_mb"]) - float(r["actual_kv_mb"])) / 1024.0
        kv_b.append(kv_gb)
        ov_b.append(ov_gb)

    xb = np.arange(len(labels_b))
    ax2.bar(xb, kv_b, width=0.52, color=ACCENTS["teal"], edgecolor=INK, linewidth=0.45, label="KV Cache", zorder=3)
    ax2.bar(xb, ov_b, width=0.52, bottom=kv_b, color=ACCENTS["terracotta"], edgecolor=INK, linewidth=0.45, label="Eager Broadcast Overhead", zorder=3)
    for xi, k, o in zip(xb, kv_b, ov_b):
        ax2.text(xi, k / 2, f"{k:.2f} GB", ha="center", va="center", color="white", fontsize=8.8, fontweight="bold")
        ax2.text(xi, k + o / 2, f"+{o:.2f} GB", ha="center", va="center", color="white", fontsize=8.2, fontweight="bold")
        ax2.text(xi, k + o + 0.25, f"{k+o:.2f} GB", ha="center", va="bottom", color=INK, fontsize=8.8, fontweight="bold")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(labels_b)
    ax2.set_ylim(0, 10.2)
    ax2.set_ylabel("Peak GPU VRAM During Decode (GB)")
    ax2.set_title("B. Eager cuBLAS Broadcast Tax", loc="left", fontsize=11.5)
    ax2.grid(axis="x", visible=False)
    ax2.legend(loc="upper right", fontsize=8.2)

    fig.suptitle("Phase A · Real Silicon Autoregressive KV-Cache Sweep (Tesla T4, fp16)", x=0.04, ha="left", fontsize=13, fontweight="bold", y=1.02)
    save_fig(fig, out_dir, "04_kv_cache_silicon_bench")


def fig05_systems_precision(results_dir: Path, out_dir: Path):
    df1 = pd.read_csv(results_dir / "leaderboard.csv").drop_duplicates(subset=["model"], keep="last").set_index("model")
    df2 = pd.read_csv(results_dir / "leaderboard_tier2.csv").drop_duplicates(subset=["model"], keep="last").set_index("model")

    entries = [
        ("v2 (bf16\nemulated)", float(df1.loc["v2_2019_gpt2", "avg_tokens_per_sec"]) / 1000, float(df1.loc["v2_2019_gpt2", "peak_vram_mb"]) / 1024, ACCENTS["stone"]),
        ("v2 (fp16\nexplicit O(N²))", float(df2.loc["t2_v2_2019_gpt2_fp16", "avg_tokens_per_sec"]) / 1000, float(df2.loc["t2_v2_2019_gpt2_fp16", "peak_vram_mb"]) / 1024, ACCENTS["charcoal"]),
        ("v3c (bf16\nexplicit O(N²))", float(df1.loc["v3c_2023_swiglu", "avg_tokens_per_sec"]) / 1000, float(df1.loc["v3c_2023_swiglu", "peak_vram_mb"]) / 1024, ACCENTS["slate"]),
        ("v4a (bf16\nSDPA fallback)", float(df1.loc["v4a_2024_flash_fused", "avg_tokens_per_sec"]) / 1000, float(df1.loc["v4a_2024_flash_fused", "peak_vram_mb"]) / 1024, ACCENTS["ochre"]),
        ("v4a (fp16\nnative SDPA)", float(df1.loc["v4a_2024_flash_fused_fp16", "avg_tokens_per_sec"]) / 1000, float(df1.loc["v4a_2024_flash_fused_fp16", "peak_vram_mb"]) / 1024, ACCENTS["teal"]),
    ]
    labels = [e[0] for e in entries]
    toks = [e[1] for e in entries]
    vram = [e[2] for e in entries]
    cols = [e[3] for e in entries]
    x = np.arange(len(entries))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.9))
    b1 = ax1.bar(x, toks, color=cols, edgecolor=INK, linewidth=0.45, width=0.62, zorder=3)
    for rect, v in zip(b1, toks):
        ax1.text(rect.get_x() + rect.get_width() / 2, v + 1.2, f"{v:.1f}k", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylim(0, 72)
    ax1.set_ylabel("Training Throughput (k tok/s)")
    ax1.set_title("A. Throughput (4.59× on v4a)", loc="left", fontsize=11.5)
    ax1.grid(axis="x", visible=False)

    b2 = ax2.bar(x, vram, color=cols, edgecolor=INK, linewidth=0.45, width=0.62, zorder=3)
    for rect, v in zip(b2, vram):
        ax2.text(rect.get_x() + rect.get_width() / 2, v + 0.14, f"{v:.2f} GB", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylim(0, 7.6)
    ax2.set_ylabel("Peak Training VRAM (GB)")
    ax2.set_title("B. Peak VRAM (−62.9% on v4a)", loc="left", fontsize=11.5)
    ax2.grid(axis="x", visible=False)

    fig.suptitle("Phase B · Turing (SM75) bfloat16 Fallback vs Native fp16 Memory-Efficient SDPA", x=0.04, ha="left", fontsize=13, fontweight="bold", y=1.02)
    save_fig(fig, out_dir, "05_systems_fp16_vs_bf16")


def fig06_moe_router(results_dir: Path, out_dir: Path):
    data = load_jsonl(results_dir / "t2_v5c_2025_deepseek_v3_fp16_metrics.jsonl")
    steps = [d["step"] for d in data]
    min_l = [d["router"]["min_load_pct"] for d in data]
    max_l = [d["router"]["max_load_pct"] for d in data]
    biases = [d["router"]["max_abs_bias"] for d in data]
    final_pct = data[-1]["router"]["global_expert_pct"]
    experts = [f"E{i}" for i in range(len(final_pct))]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.7))
    xe = np.arange(len(experts))
    ax1.bar(xe, final_pct, color=ACCENTS["slate"], edgecolor=INK, linewidth=0.45, width=0.62, zorder=3)
    ax1.axhline(12.5, color=ACCENTS["terracotta"], linestyle="--", linewidth=1.3, label="Ideal Uniform (12.50%)")
    for xi, v in zip(xe, final_pct):
        ax1.text(xi, v + 0.08, f"{v:.2f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax1.set_xticks(xe)
    ax1.set_xticklabels(experts)
    ax1.set_ylim(11.0, 13.4)
    ax1.set_ylabel("Share of Routed Tokens (%)")
    ax1.set_title("A. Final Routed Load (Step 6,102, norm_H=1.0000)", loc="left", fontsize=11)
    ax1.grid(axis="x", visible=False)
    ax1.legend(loc="upper right", fontsize=8.5)

    ax2.fill_between(steps, min_l, max_l, color=ACCENTS["teal"], alpha=0.22, label="Per-Layer Min–Max Load (%)")
    ax2.axhline(12.5, color=ACCENTS["terracotta"], linestyle="--", linewidth=1.2)
    ax2.set_xlabel("Training Step (6,103 total · 200M tokens)")
    ax2.set_ylabel("Expert Load Share (%)", color=ACCENTS["teal"])
    ax2.set_ylim(11.6, 13.4)
    ax2.set_title("B. Balance Band & Online Bias Controller", loc="left", fontsize=11)

    ax2b = ax2.twinx()
    ax2b.spines["top"].set_visible(False)
    ax2b.plot(steps, biases, color=ACCENTS["burgundy"], linewidth=2.1, marker="s", markersize=4.5, label="max |expert_bias|")
    ax2b.set_ylabel("max |expert_bias|", color=ACCENTS["burgundy"])
    ax2b.set_ylim(0.15, 0.58)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2b.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=8.3)

    fig.suptitle("Phase C & F · DeepSeek-V3 Auxiliary-Loss-Free MoE Router Telemetry (200M Tokens)", x=0.04, ha="left", fontsize=13, fontweight="bold", y=1.02)
    save_fig(fig, out_dir, "06_moe_router_telemetry")


def main():
    setup_style()
    results_dir = Path("results")
    out_dir = Path("docs/figures")
    fig01_tier1_ladder(results_dir, out_dir)
    fig02_tier1_curves(results_dir, out_dir)
    fig03_tier2_chinchilla(results_dir, out_dir)
    fig04_kv_cache(results_dir, out_dir)
    fig05_systems_precision(results_dir, out_dir)
    fig06_moe_router(results_dir, out_dir)
    print("Done! All 6 figures written to docs/figures/.")


if __name__ == "__main__":
    main()
