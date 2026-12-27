"""Mechanistic Diagnostics for llm-evolution (v2 vs. v6c vs. t2_v6b).

Loads the 3 hosted SafeTensors checkpoints + tokenizer from Hugging Face Hub on CPU and measures:
  1. Cross-entropy loss by token position (0..511) — shows how effectively each era exploits
     in-context history from early tokens to late tokens.
  2. Per-layer max attention logit magnitude & normalized attention entropy (Layers 0..13) —
     directly visualizes QK-Norm bounding attention logits compared to unnormalized GPT-2.

Outputs:
  - Crisp CLI summary table
  - results/mechanistic_diagnostics.json
  - docs/figures/07_mechanistic_diagnostics.png (+ .svg)

Usage (from repo root):
  uv run --extra cpu --extra viz --with huggingface_hub --with safetensors --with tokenizers \
    --link-mode=copy python scripts/diagnose.py
"""

import argparse
import importlib
import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

HF_REPO = "arsinghin/llm-evolution-checkpoints"
SEQ_LEN = 512
VOCAB_SIZE = 8192

MODELS_SPEC = [
    {
        "key": "v2",
        "label": "v2 · 2019 GPT-2 (50M, No QK-Norm)",
        "short": "v2 (2019 GPT-2)",
        "module": "v2_2019_gpt2",
        "file": "v2_2019_gpt2_fp16.safetensors",
        "color": "#6B7280",
        "linestyle": "--",
    },
    {
        "key": "v6c",
        "label": "v6c · 2026 MLA+MoE+QK+Muon (50M)",
        "short": "v6c (2026 MoE)",
        "module": "v6c_2026_deepseek_qknorm",
        "file": "v6c_2026_frontier_moe_fp16.safetensors",
        "color": "#6E1D34",
        "linestyle": "-",
    },
    {
        "key": "t2_v6b",
        "label": "t2_v6b · 2026 Dense QK+Muon (200M)",
        "short": "t2_v6b (2026 Muon)",
        "module": "v6a_2025_qknorm",
        "file": "t2_v6b_2026_muon_fp16.safetensors",
        "color": "#1E3A5F",
        "linestyle": "-",
    },
]

# Built-in educational evaluation passages (FineWeb-Edu style) so anyone can run
# diagnostics on CPU without downloading the 100M training shard.
DEFAULT_EVAL_CORPUS = """
In modern computer architecture, the gap between processor compute speed and main memory
bandwidth is often called the memory wall. While arithmetic logic units can execute trillions
of floating-point operations per second, fetching weights and activations from off-chip DRAM
consumes far more energy and wall-clock time than multiplying two numbers in registers. To hide
this latency, hardware designers organize memory into a strict hierarchy of small, fast SRAM
caches sitting directly beside compute cores, backed by larger but slower pools of HBM or GDDR.
When an algorithm exhibits high arithmetic intensity—performing many operations per byte loaded—
it becomes compute-bound and saturates the silicon. When it performs only a few operations per
byte loaded, as in autoregressive language model decoding at batch size one, it becomes
memory-bandwidth-bound and leaves most tensor cores idle.

Attention mechanisms in transformer models illustrate this trade-off clearly. During prefill,
the model processes all prompt tokens in parallel, turning attention projections into large
matrix-matrix multiplications that achieve high hardware utilization. During autoregressive
decoding, however, the model generates one token at a time and must reload the entire key and
value cache of all preceding tokens from memory at every step. In standard multi-head attention,
every query head maintains its own dedicated key and value vectors, causing the KV cache to grow
linearly with sequence length, batch size, number of layers, and hidden dimension. Grouped-query
attention reduces this footprint by sharing key and value heads across groups of query heads.
Multi-head latent attention pushes compression even further by projecting keys and values into a
single low-rank latent vector and absorbing the up-projection matrices into the query and output
weights at inference time.

Photosynthesis is the biochemical process by which plants, algae, and certain bacteria convert
light energy into chemical energy stored in carbohydrate molecules. Inside plant cells,
chloroplasts house stacks of thylakoid membranes containing chlorophyll pigments that absorb
red and blue wavelengths of sunlight while reflecting green light. In the light-dependent
reactions, absorbed photons excite electrons in photosystem II, driving the splitting of water
molecules into oxygen gas, protons, and electrons. As these electrons travel down the electron
transport chain toward photosystem I, they pump protons across the thylakoid membrane to create
an electrochemical gradient. ATP synthase harvests this proton-motive force to synthesize ATP,
while NADP+ reductase generates NADPH. In the subsequent Calvin cycle inside the stroma, the
enzyme RuBisCO fixes atmospheric carbon dioxide into organic three-carbon intermediates using
the ATP and NADPH produced earlier.

Plate tectonics provides the unifying geological framework for understanding earthquakes,
volcanic arcs, mountain building, and the drift of continents across Earth's surface. The rigid
outer shell of the planet, known as the lithosphere, is fractured into roughly a dozen major
tectonic plates that glide slowly over the hotter, ductile asthenosphere beneath them. At
divergent boundaries such as the Mid-Atlantic Ridge, plates pull apart and upwelling magma
solidifies to form new oceanic crust. At convergent boundaries, dense oceanic lithosphere
subducts beneath lighter continental crust, triggering partial melting in the mantle wedge and
feeding explosive stratovolcanoes along the margin. When two continental plates collide, neither
subducts readily; instead, the crust buckles and thickens into towering mountain ranges like the
Himalayas. Transform boundaries, such as the San Andreas Fault, accommodate horizontal sliding
motion where locked segments accumulate elastic strain until sudden rupture releases seismic waves.

The history of probability theory began in the seventeenth century with correspondence between
Blaise Pascal and Pierre de Fermat regarding how to divide stakes fairly in an interrupted game
of chance. From those practical puzzles grew a rigorous mathematical discipline for reasoning
under uncertainty. In the eighteenth century, Thomas Bayes and Pierre-Simon Laplace formalized
how rational beliefs should update when new evidence arrives, laying the foundation for modern
statistical inference and machine learning. Later, Andrey Kolmogorov placed probability on a
measure-theoretic footing using three axioms: non-negativity, unit total probability, and
countable additivity over disjoint events. Today, information theory—pioneered by Claude Shannon
in 1948—connects probability directly to compression and language modeling: the cross-entropy
loss of a predictive model measures the average number of bits required to encode unseen text
using the model's estimated token distribution.

Distributed consensus algorithms allow a cluster of unreliable computers to agree on a single
ordered log of state transitions despite network partitions, packet delays, and sudden machine
crashes. Early theoretical work established the FLP impossibility result, proving that no
deterministic asynchronous protocol can guarantee both safety and liveness if even a single node
can fail silently. Practical systems such as Paxos and Raft navigate this constraint by relying
on randomized election timeouts and majority quorums. In Raft, a cluster elects a single leader
who accepts client writes, appends them to a local replicated log, and broadcasts AppendEntries
messages to followers. Once a majority of nodes persist an entry to stable storage, the leader
commits it and applies the command to its deterministic state machine. If the leader crashes, a
follower with an up-to-date log wins a new term election, ensuring that committed entries are
never lost.
"""


def build_eval_batches(tok: Tokenizer, text: str, seq_len: int = SEQ_LEN, max_windows: int = 4) -> torch.Tensor:
    ids = tok.encode(text).ids
    needed = (seq_len + 1) * max_windows
    while len(ids) < needed:
        ids = ids + ids
    windows = []
    stride = max((len(ids) - (seq_len + 1)) // max(max_windows - 1, 1), 1)
    for i in range(max_windows):
        start = i * stride
        chunk = ids[start : start + seq_len + 1]
        if len(chunk) == seq_len + 1:
            windows.append(chunk)
    return torch.tensor(windows, dtype=torch.long)  # (B, seq_len + 1)


def _compute_attn_stats_from_scores(scores: torch.Tensor, softmax_fn) -> tuple[float, float]:
    """Given causal masked scores (B, H, T, T), compute max|logit| and mean normalized entropy."""
    finite_mask = torch.isfinite(scores)
    max_logit = float(scores[finite_mask].abs().max().item()) if finite_mask.any() else 0.0

    # Use unpatched softmax_fn to avoid recursion when F.softmax is monkey-patched
    probs = softmax_fn(scores, dim=-1)
    t_len = scores.size(-1)
    start_t = min(16, max(t_len - 1, 1))
    p_slice = probs[:, :, start_t:, :]  # (B, H, T', T)
    ent = -(p_slice * (p_slice.clamp_min(1e-12)).log()).sum(dim=-1)  # (B, H, T')
    denom = torch.log(torch.arange(start_t + 1, t_len + 1, dtype=scores.dtype, device=scores.device))
    norm_ent = float((ent / denom.view(1, 1, -1)).mean().item())
    return max_logit, norm_ent


@torch.no_grad()
def analyze_model(model: torch.nn.Module, batch: torch.Tensor) -> dict:
    """Measure per-position cross-entropy loss and per-layer attention logit/entropy stats."""
    x = batch[:, :-1]  # (B, T)
    y = batch[:, 1:]   # (B, T)
    bsz, seq_len = x.shape

    layer_max_logits: list[float] = []
    layer_norm_ent: list[float] = []

    orig_sdpa = F.scaled_dot_product_attention
    orig_softmax = F.softmax
    orig_torch_softmax = torch.softmax

    causal_mask = torch.triu(
        torch.full((seq_len, seq_len), float("-inf"), dtype=torch.float32), diagonal=1
    )

    def wrapped_sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **kwargs):
        d_k = query.size(-1)
        sc = (1.0 / math.sqrt(d_k)) if scale is None else scale
        k_use = key
        if key.size(1) != query.size(1):
            rep = query.size(1) // key.size(1)
            k_use = key.repeat_interleave(rep, dim=1)
        scores = torch.matmul(query.float(), k_use.float().transpose(-2, -1)) * sc
        if is_causal:
            scores = scores + causal_mask[: scores.size(-2), : scores.size(-1)].to(scores.device)
        elif attn_mask is not None:
            scores = scores + attn_mask
        ml, ne = _compute_attn_stats_from_scores(scores, orig_softmax)
        layer_max_logits.append(ml)
        layer_norm_ent.append(ne)
        return orig_sdpa(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale, **kwargs)

    def _capture_manual_softmax(inp: torch.Tensor, dim: int | None):
        if (
            inp.ndim == 4
            and inp.size(-1) == seq_len
            and inp.size(-2) == seq_len
            and (dim == -1 or dim == 3)
        ):
            ml, ne = _compute_attn_stats_from_scores(inp.float(), orig_softmax)
            layer_max_logits.append(ml)
            layer_norm_ent.append(ne)

    def wrapped_f_softmax(inp, dim=None, *args, **kwargs):
        _capture_manual_softmax(inp, dim)
        return orig_softmax(inp, dim=dim, *args, **kwargs)

    def wrapped_torch_softmax(inp, dim, *args, **kwargs):
        _capture_manual_softmax(inp, dim)
        return orig_torch_softmax(inp, dim, *args, **kwargs)

    F.scaled_dot_product_attention = wrapped_sdpa
    F.softmax = wrapped_f_softmax
    torch.softmax = wrapped_torch_softmax
    try:
        logits, _ = model(x)
    finally:
        F.scaled_dot_product_attention = orig_sdpa
        F.softmax = orig_softmax
        torch.softmax = orig_torch_softmax

    token_losses = F.cross_entropy(
        logits.float().reshape(-1, logits.size(-1)),
        y.reshape(-1),
        reduction="none",
    ).view(bsz, seq_len)
    pos_loss = token_losses.mean(dim=0).tolist()  # length 512

    early_loss = float(np.mean(pos_loss[8:64]))
    late_loss = float(np.mean(pos_loss[256:512]))
    context_gain = early_loss - late_loss

    return {
        "pos_loss": [round(v, 4) for v in pos_loss],
        "early_loss_8_64": round(early_loss, 4),
        "late_loss_256_512": round(late_loss, 4),
        "context_gain_nats": round(context_gain, 4),
        "layer_max_logits": [round(v, 3) for v in layer_max_logits],
        "layer_norm_entropy": [round(v, 4) for v in layer_norm_ent],
        "mean_max_logit": round(float(np.mean(layer_max_logits)), 3) if layer_max_logits else 0.0,
        "peak_max_logit": round(float(np.max(layer_max_logits)), 3) if layer_max_logits else 0.0,
        "mean_norm_entropy": round(float(np.mean(layer_norm_ent)), 4) if layer_norm_ent else 0.0,
    }


def make_figure(results: dict, out_png: Path, out_svg: Path) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": "#D1D5DB",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.color": "#E5E7EB",
        "grid.linestyle": "-",
        "grid.linewidth": 0.6,
        "figure.facecolor": "#FAF9F6",
        "axes.facecolor": "#FFFFFF",
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=200)
    fig.subplots_adjust(wspace=0.24, top=0.82, bottom=0.15, left=0.06, right=0.97)

    # Panel A: Loss by token position (16-token binned average)
    bin_size = 16
    centers = np.arange(bin_size // 2, SEQ_LEN, bin_size)
    for spec in MODELS_SPEC:
        r = results[spec["key"]]
        arr = np.array(r["pos_loss"], dtype=np.float64).reshape(-1, bin_size).mean(axis=1)
        ax1.plot(
            centers,
            arr,
            label=f"{spec['short']} (late={r['late_loss_256_512']:.2f})",
            color=spec["color"],
            linestyle=spec["linestyle"],
            linewidth=2.2,
        )

    ax1.axvline(256, color="#9CA3AF", linestyle=":", linewidth=1.2)
    ymin, ymax = ax1.get_ylim()
    ax1.text(262, ymin + 0.04 * (ymax - ymin), "Eval window (256..511)", fontsize=8.5, color="#6B7280", va="bottom")
    ax1.set_title("A. Cross-Entropy Loss by Token Position", fontsize=12, fontweight="bold", color="#111827", pad=10)
    ax1.set_xlabel("Token Position in 512-Token Context (16-token bins)", fontsize=10, color="#374151")
    ax1.set_ylabel("Cross-Entropy Loss (nats, lower is better)", fontsize=10, color="#374151")
    ax1.set_xlim(0, SEQ_LEN)
    ax1.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#E5E7EB", fontsize=8.8, loc="upper right")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Max attention logit magnitude per layer (0..13)
    for spec in MODELS_SPEC:
        r = results[spec["key"]]
        vals = r["layer_max_logits"]
        if not vals:
            continue
        layers = np.arange(len(vals))
        ax2.plot(
            layers,
            vals,
            marker="o",
            markersize=4.5,
            label=f"{spec['short']} (peak={r['peak_max_logit']:.1f})",
            color=spec["color"],
            linestyle=spec["linestyle"],
            linewidth=2.2,
        )

    ax2.set_title("B. Max Attention Logit Magnitude Across Layers", fontsize=12, fontweight="bold", color="#111827", pad=10)
    ax2.set_xlabel("Transformer Layer (0 → 13)", fontsize=10, color="#374151")
    ax2.set_ylabel("Peak |Q·Kᵀ / √d| Before Softmax", fontsize=10, color="#374151")
    ax2.set_xticks(range(0, 14))
    ax2.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#E5E7EB", fontsize=8.8, loc="upper right")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(
        "Mechanistic Diagnostics: Context Utilization & QK-Norm Attention Logit Control (2019 → 2026)",
        fontsize=13.5,
        fontweight="bold",
        color="#111827",
        y=0.95,
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=220, facecolor=fig.get_facecolor())
    fig.savefig(out_svg, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved figures: {out_png} and {out_svg}")


def main():
    p = argparse.ArgumentParser(description="Run mechanistic diagnostics on hosted llm-evolution checkpoints.")
    p.add_argument("--text-file", type=Path, default=None, help="Optional custom UTF-8 text file for evaluation")
    p.add_argument("--windows", type=int, default=4, help="Number of 512-token windows to average")
    p.add_argument("--out-json", type=Path, default=Path("results/mechanistic_diagnostics.json"))
    p.add_argument("--out-png", type=Path, default=Path("docs/figures/07_mechanistic_diagnostics.png"))
    p.add_argument("--out-svg", type=Path, default=Path("docs/figures/07_mechanistic_diagnostics.svg"))
    args = p.parse_args()

    tok_path = hf_hub_download(repo_id=HF_REPO, filename="tokenizer.json")
    tok = Tokenizer.from_file(tok_path)

    eval_text = args.text_file.read_text(encoding="utf-8") if args.text_file else DEFAULT_EVAL_CORPUS
    batch = build_eval_batches(tok, eval_text, seq_len=SEQ_LEN, max_windows=args.windows)
    print(f"Prepared {batch.size(0)} x {SEQ_LEN}-token diagnostic windows.\n")

    results: dict[str, dict] = {}
    for spec in MODELS_SPEC:
        print(f"Analyzing {spec['label']}...")
        mod = importlib.import_module(f"models.{spec['module']}.model")
        model = mod.build_model(vocab_size=VOCAB_SIZE, seq_len=SEQ_LEN)
        ckpt_path = hf_hub_download(repo_id=HF_REPO, filename=spec["file"])
        state = load_file(ckpt_path, device="cpu")
        cleaned = {k.removeprefix("_orig_mod."): v for k, v in state.items()}
        model.load_state_dict(cleaned, strict=True)
        model.float().eval()

        results[spec["key"]] = analyze_model(model, batch)

    print("\n" + "=" * 92)
    print(f"{'Model':34s} | {'Early(8-63)':>11s} | {'Late(256-511)':>13s} | {'Ctx Gain':>8s} | {'Peak|Logit|':>11s} | {'Mean H':>6s}")
    print("-" * 92)
    for spec in MODELS_SPEC:
        r = results[spec["key"]]
        print(
            f"{spec['label']:34s} | {r['early_loss_8_64']:11.4f} | {r['late_loss_256_512']:13.4f} | "
            f"{r['context_gain_nats']:+8.4f} | {r['peak_max_logit']:11.2f} | {r['mean_norm_entropy']:6.4f}"
        )
    print("=" * 92 + "\n")

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Saved raw telemetry: {args.out_json}")

    make_figure(results, args.out_png, args.out_svg)


if __name__ == "__main__":
    main()
