"""Build and deploy the free Hugging Face Static Space (`arsinghin/llm-evolution-arena`).

1. Loads the 3 SafeTensors checkpoints (v2, v6c, t2_v6b) + tokenizer.json from HF Hub cache.
2. Generates real, unedited completions across 6 curated prompts and captures all 14 layers
   of v6c top-2 MoE expert routing telemetry into `space_static/data.json`.
3. Writes a self-contained, light-mode editorial `space_static/index.html` and `README.md`
   (`sdk: static`, `app_file: index.html`) and deploys to Hugging Face Spaces (100% free).

Usage (from repo root):
  export HF_TOKEN="hf_..."
  uv run --extra cpu --with huggingface_hub --with safetensors --with tokenizers --link-mode=copy \
    python scripts/deploy_static_space.py
"""

import argparse
import importlib
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from huggingface_hub import HfApi, hf_hub_download
from safetensors.torch import load_file
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

HF_MODEL_REPO = "arsinghin/llm-evolution-checkpoints"
SEQ_LEN = 512
VOCAB_SIZE = 8192

PROMPTS = [
    {
        "id": "attention",
        "label": "Neural Attention",
        "prompt": "In modern neural networks, attention mechanisms",
    },
    {
        "id": "systems",
        "label": "Distributed Caching",
        "prompt": "In distributed computer systems, caching is used to",
    },
    {
        "id": "math",
        "label": "History of Mathematics",
        "prompt": "The history of mathematics begins with",
    },
    {
        "id": "biology",
        "label": "Photosynthesis",
        "prompt": "Photosynthesis is the biological process by which",
    },
    {
        "id": "physics",
        "label": "Quantum Mechanics",
        "prompt": "In quantum mechanics, the wave function describes",
    },
    {
        "id": "economics",
        "label": "Scientific Method",
        "prompt": "The scientific method relies on controlled experiments to",
    },
]

MODELS_META = {
    "v2": {
        "title": "2019 GPT-2 Baseline (v2)",
        "era": "2019",
        "module": "v2_2019_gpt2",
        "file": "v2_2019_gpt2_fp16.safetensors",
        "budget": "50M tokens",
        "val_bpb": "1.7648",
        "params": "13.29M",
        "kv_elems": 512,
        "kv_comp": "1.0x",
        "notes": "Pre-LN + Learned Pos + GELU + AdamW",
    },
    "v6c": {
        "title": "2026 Frontier MoE (v6c)",
        "era": "2026",
        "module": "v6c_2026_deepseek_qknorm",
        "file": "v6c_2026_frontier_moe_fp16.safetensors",
        "budget": "50M tokens",
        "val_bpb": "1.4355",
        "params": "30.75M (13.20M active)",
        "kv_elems": 80,
        "kv_comp": "6.4x",
        "notes": "MLA + 8-Expert Sparse MoE + QK-Norm + Router-Safe Muon",
    },
    "t2_v6b": {
        "title": "2026 Dense Muon (t2_v6b)",
        "era": "2026",
        "module": "v6a_2025_qknorm",
        "file": "t2_v6b_2026_muon_fp16.safetensors",
        "budget": "200M tokens",
        "val_bpb": "1.2978",
        "params": "13.17M",
        "kv_elems": 512,
        "kv_comp": "1.0x",
        "notes": "RoPE + RMSNorm + SwiGLU + QK-Norm + Muon (Tier-2)",
    },
}

SPACE_README = """---
title: LLM Evolution Arena (2019 -> 2026)
emoji: 🔬
colorFrom: blue
colorTo: gray
sdk: static
app_file: index.html
pinned: false
license: mit
---

# llm-evolution Arena (2019 -> 2026)

Interactive static arena for [`arsinghin/llm-evolution`](https://github.com/arsinghin/llm-evolution) showcasing real unedited completions from our SafeTensors checkpoints ([`arsinghin/llm-evolution-checkpoints`](https://huggingface.co/arsinghin/llm-evolution-checkpoints)), a 14-layer **DeepSeek-V3 MoE routing scrubber**, and an interactive **KV-cache compression calculator**.
"""


def load_assets() -> tuple[Tokenizer, dict[str, torch.nn.Module]]:
    tok_path = hf_hub_download(repo_id=HF_MODEL_REPO, filename="tokenizer.json")
    tok = Tokenizer.from_file(tok_path)

    models: dict[str, torch.nn.Module] = {}
    for key, cfg in MODELS_META.items():
        print(f"Loading {key} ({cfg['file']})...")
        mod = importlib.import_module(f"models.{cfg['module']}.model")
        model = mod.build_model(vocab_size=VOCAB_SIZE, seq_len=SEQ_LEN)
        ckpt_path = hf_hub_download(repo_id=HF_MODEL_REPO, filename=cfg["file"])
        state = load_file(ckpt_path, device="cpu")
        cleaned = {k.removeprefix("_orig_mod."): v for k, v in state.items()}
        model.load_state_dict(cleaned, strict=True)
        model.float().eval()
        models[key] = model

    return tok, models


@torch.no_grad()
def sample_model(
    model: torch.nn.Module,
    prompt_ids: list[int],
    max_new_tokens: int = 64,
    temperature: float = 0.8,
    top_k: int = 40,
    seed: int = 42,
) -> tuple[list[int], float]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    idx = torch.tensor([prompt_ids], dtype=torch.long)
    t0 = time.perf_counter()

    for _ in range(max_new_tokens):
        idx_cond = idx[:, -SEQ_LEN:]
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :] / temperature
        k = min(top_k, logits.size(-1))
        v, _ = torch.topk(logits, k)
        logits = logits.masked_fill(logits < v[:, [-1]], float("-inf"))
        probs = F.softmax(logits, dim=-1)
        next_tok = torch.multinomial(probs, num_samples=1, generator=gen)
        idx = torch.cat([idx, next_tok], dim=1)

    return idx[0].tolist(), time.perf_counter() - t0


@torch.no_grad()
def capture_all_moe_layers(
    v6c_model: torch.nn.Module, tok: Tokenizer, token_ids: list[int]
) -> dict:
    """Capture top-2 expert assignments for all 14 layers of v6c in a single forward pass."""
    seq_ids = token_ids[-SEQ_LEN:]
    captured: dict[int, torch.Tensor] = {}
    handles = []

    for layer_idx, block in enumerate(v6c_model.blocks):
        def make_hook(li: int):
            def _hook(_mod, _inp, out):
                captured[li] = out.detach().cpu()
            return _hook

        handles.append(block.moe.router.register_forward_hook(make_hook(layer_idx)))

    try:
        idx = torch.tensor([seq_ids], dtype=torch.long)
        v6c_model(idx)
    finally:
        for h in handles:
            h.remove()

    tokens_str = [tok.decode([tid]) for tid in seq_ids]
    layers_data = []
    for layer_idx, block in enumerate(v6c_model.blocks):
        raw = captured[layer_idx]
        # Handle both (B, T, 8) and flattened (B*T, 8) router outputs cleanly
        logits = raw[0] if raw.ndim == 3 else raw
        scores = torch.sigmoid(logits)
        bias = getattr(block.moe, "expert_bias", None)
        if bias is not None:
            scores = scores + bias.detach().cpu()
        top2 = torch.topk(scores, k=2, dim=-1).indices.tolist()

        counts = [0] * 8
        for e1, e2 in top2:
            counts[e1] += 1
            counts[e2] += 1
        total = max(sum(counts), 1)
        pcts = [round(100.0 * c / total, 1) for c in counts]
        probs = [c / total for c in counts if c > 0]
        norm_h = round(-sum(p * math.log(p) for p in probs) / math.log(8), 4) if probs else 0.0

        layers_data.append({
            "layer": layer_idx,
            "top2": top2,
            "pcts": pcts,
            "norm_h": norm_h,
        })

    return {
        "tokens": tokens_str,
        "layers": layers_data,
    }


INDEX_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>llm-evolution Arena (2019 → 2026)</title>
  <style>
    :root {
      --bg: #FAF9F6;
      --surface: #FFFFFF;
      --border: #E5E7EB;
      --ink: #111827;
      --muted: #4B5563;
      --subtle: #6B7280;
      --accent: #1E3A5F;
      --accent-soft: #EEF4FA;
      --burgundy: #6E1D34;
      --sage: #1E5631;
      --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 0;
      background: var(--bg);
      color: var(--ink);
      font-family: var(--sans);
      line-height: 1.55;
    }
    .wrap {
      max-width: 1180px;
      margin: 0 auto;
      padding: 28px 20px 56px;
    }
    header {
      border-bottom: 1px solid var(--border);
      padding-bottom: 18px;
      margin-bottom: 24px;
    }
    h1 {
      margin: 0 0 8px;
      font-size: 28px;
      letter-spacing: -0.02em;
      color: var(--ink);
    }
    .subtitle {
      margin: 0 0 12px;
      color: var(--muted);
      font-size: 15px;
      max-width: 880px;
    }
    .links {
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      font-size: 13px;
    }
    .links a {
      color: var(--accent);
      text-decoration: none;
      padding: 4px 10px;
      border-radius: 6px;
      background: var(--surface);
      border: 1px solid var(--border);
      font-weight: 500;
    }
    .links a:hover { background: var(--accent-soft); border-color: var(--accent); }

    .section-title {
      font-size: 18px;
      font-weight: 700;
      margin: 28px 0 12px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 8px;
    }
    .pill-bar {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-bottom: 16px;
    }
    .prompt-btn {
      cursor: pointer;
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--ink);
      padding: 7px 13px;
      border-radius: 8px;
      font-size: 13px;
      font-weight: 500;
      transition: all 0.12s ease;
    }
    .prompt-btn:hover { border-color: var(--accent); background: var(--accent-soft); }
    .prompt-btn.active {
      background: var(--accent);
      color: #FFFFFF;
      border-color: var(--accent);
    }
    .prompt-banner {
      background: var(--surface);
      border: 1px solid var(--border);
      border-left: 4px solid var(--accent);
      border-radius: 8px;
      padding: 12px 16px;
      margin-bottom: 18px;
      font-size: 14px;
    }
    .prompt-banner code {
      font-family: var(--mono);
      font-size: 13px;
      color: var(--ink);
      background: #F3F4F6;
      padding: 2px 6px;
      border-radius: 4px;
    }
    .grid-3 {
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 16px;
    }
    @media (max-width: 900px) { .grid-3 { grid-template-columns: 1fr; } }

    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 16px;
      display: flex;
      flex-direction: column;
      gap: 10px;
    }
    .card-head {
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      gap: 8px;
    }
    .card-title { font-weight: 700; font-size: 15px; }
    .badge {
      font-family: var(--mono);
      font-size: 11px;
      padding: 2px 7px;
      border-radius: 999px;
      background: #F3F4F6;
      color: var(--muted);
      white-space: nowrap;
    }
    .badge.best { background: #E8F6EF; color: var(--sage); font-weight: 600; }
    .badge.moe { background: #F9EBEA; color: var(--burgundy); font-weight: 600; }
    .meta-line {
      font-size: 12px;
      color: var(--subtle);
      font-family: var(--mono);
    }
    .completion {
      background: #F9FAFB;
      border: 1px solid #EEF0F3;
      border-radius: 8px;
      padding: 12px;
      font-size: 13.5px;
      line-height: 1.6;
      white-space: pre-wrap;
      flex: 1;
    }
    .completion .prompt-span {
      font-weight: 600;
      color: var(--accent);
      background: var(--accent-soft);
      padding: 1px 2px;
      border-radius: 3px;
    }

    .panel {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 18px;
    }
    .controls-row {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 18px;
      margin-bottom: 14px;
      font-size: 13px;
    }
    .controls-row label { font-weight: 600; color: var(--ink); }
    input[type="range"] { accent-color: var(--accent); cursor: pointer; }
    .token-flow {
      line-height: 2.15;
      margin-bottom: 16px;
      padding: 10px;
      background: #FCFBF9;
      border: 1px solid #EEF0F3;
      border-radius: 8px;
    }
    .tok-pill {
      display: inline-flex;
      align-items: baseline;
      gap: 4px;
      margin: 3px 3px;
      padding: 2px 7px;
      border-radius: 6px;
      font-family: var(--mono);
      font-size: 12.5px;
      border: 1px solid rgba(0,0,0,0.08);
    }
    .tok-pill sub { font-size: 9.5px; opacity: 0.78; }
    .bars-grid {
      display: grid;
      grid-template-columns: repeat(2, 1fr);
      gap: 8px 24px;
    }
    @media (max-width: 700px) { .bars-grid { grid-template-columns: 1fr; } }
    .bar-row {
      display: flex;
      align-items: center;
      gap: 8px;
      font-size: 12px;
      font-family: var(--mono);
    }
    .bar-track {
      flex: 1;
      height: 13px;
      background: #F1F3F5;
      border-radius: 4px;
      overflow: hidden;
    }
    .bar-fill { height: 100%; border-radius: 4px; }

    .kv-grid {
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 14px;
      margin-top: 12px;
    }
    @media (max-width: 800px) { .kv-grid { grid-template-columns: 1fr; } }
    .kv-card {
      background: #F9FAFB;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 12px 14px;
    }
    .kv-val {
      font-family: var(--mono);
      font-size: 22px;
      font-weight: 700;
      margin: 4px 0;
    }
    .local-box {
      margin-top: 24px;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 16px;
      font-size: 13px;
    }
    .local-box pre {
      margin: 10px 0 0;
      padding: 12px;
      background: #F3F4F6;
      border-radius: 8px;
      overflow-x: auto;
      font-family: var(--mono);
      font-size: 12px;
    }
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <h1>llm-evolution Arena (2019 → 2026)</h1>
      <p class="subtitle">
        Side-by-side unedited completions from checkpoints trained from scratch on the <strong>same frozen FineWeb-Edu 100M shard, 8,192-vocab BPE tokenizer, and ~13.2M active parameters/token</strong> on a single NVIDIA Tesla T4 — plus an interactive 14-layer DeepSeek-V3 MoE routing scrubber and KV-cache calculator.
      </p>
      <div class="links">
        <a href="https://github.com/arsinghin/llm-evolution" target="_blank" rel="noopener">GitHub Repository</a>
        <a href="https://github.com/arsinghin/llm-evolution/blob/main/REPORT.md" target="_blank" rel="noopener">Technical Report (REPORT.md)</a>
        <a href="https://huggingface.co/arsinghin/llm-evolution-checkpoints" target="_blank" rel="noopener">SafeTensors Checkpoints</a>
        <a href="https://github.com/arsinghin/llm-evolution/blob/main/docs/OPEN_QUESTIONS.md" target="_blank" rel="noopener">Open v7 Research Backlog</a>
      </div>
    </header>

    <div class="section-title">
      <span>1. Side-by-Side 3-Era Completions</span>
      <span class="badge" id="decode-meta">temp=0.8 · top_k=40 · seed=42 · 64 new tokens</span>
    </div>

    <div class="pill-bar" id="prompt-buttons"></div>
    <div class="prompt-banner" id="prompt-banner">Loading real checkpoint completions...</div>
    <div class="grid-3" id="cards-container"></div>

    <div class="section-title">
      <span>2. DeepSeek-V3 MoE Routing Scrubber (v6c · Layers 0–13)</span>
      <span class="badge moe" id="layer-entropy">norm_H = 1.0000</span>
    </div>
    <div class="panel">
      <div class="controls-row">
        <label for="layer-slider">Transformer Layer: <span id="layer-label" style="font-family:var(--mono);">Layer 7</span></label>
        <input id="layer-slider" type="range" min="0" max="13" value="7" step="1" style="width:240px;" />
        <span style="color:var(--subtle);font-size:12px;">Hover any token to see its exact top-2 routed experts (E0–E7).</span>
      </div>
      <div class="token-flow" id="token-flow"></div>
      <div style="font-size:12px;font-weight:600;color:var(--muted);margin-bottom:8px;">
        Per-Layer Expert Load Distribution (Ideal Uniform = 12.5%)
      </div>
      <div class="bars-grid" id="expert-bars"></div>
    </div>

    <div class="section-title">
      <span>3. Silicon-Verified KV-Cache Compression Calculator (14 Layers, fp16)</span>
      <span class="badge">d_model=256 · 8Q heads</span>
    </div>
    <div class="panel">
      <div class="controls-row">
        <label for="kv-batch">Batch Size: <span id="kv-batch-val" style="font-family:var(--mono);">64</span></label>
        <input id="kv-batch" type="range" min="1" max="256" value="64" step="1" style="width:180px;" />
        <label for="kv-ctx">Context Length: <span id="kv-ctx-val" style="font-family:var(--mono);">4,096</span></label>
        <input id="kv-ctx" type="range" min="512" max="32768" value="4096" step="512" style="width:200px;" />
      </div>
      <div class="kv-grid" id="kv-cards"></div>
    </div>

    <div class="local-box">
      <strong>Want to test your own custom prompts on CPU?</strong>
      Run any SafeTensors checkpoint locally in one command (auto-downloads weights and <code>tokenizer.json</code> from Hugging Face Hub):
      <pre>git clone https://github.com/arsinghin/llm-evolution.git &amp;&amp; cd llm-evolution
uv run --extra cpu --with huggingface_hub --with safetensors --with tokenizers \
  python scripts/sample.py \
  --model v6c_2026_deepseek_qknorm \
  --hf-repo arsinghin/llm-evolution-checkpoints \
  --hf-file v6c_2026_frontier_moe_fp16.safetensors \
  --prompt "Your custom prompt here" --max-new-tokens 80 --temperature 0.8 --top-k 40</pre>
    </div>
  </div>

  <script>
    const EXPERT_COLORS = [
      ["#E6F0FA", "#1B4F72"],
      ["#E8F6EF", "#145A32"],
      ["#FEF5E7", "#7E5109"],
      ["#FDEDEC", "#78281F"],
      ["#F4ECF7", "#4A235A"],
      ["#EBF5FB", "#154360"],
      ["#F9EBEA", "#641E16"],
      ["#F2F4F4", "#2C3E50"]
    ];

    let DATA = null;
    let activePromptIdx = 0;

    function escHtml(str) {
      return str
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
    }

    function fmtMem(bytes) {
      const mb = bytes / (1024 * 1024);
      if (mb >= 1024) return (mb / 1024).toFixed(2) + " GB";
      if (mb >= 10) return mb.toFixed(1) + " MB";
      return (bytes / 1024).toFixed(1) + " KB";
    }

    function renderPromptButtons() {
      const bar = document.getElementById("prompt-buttons");
      bar.innerHTML = "";
      DATA.samples.forEach((s, idx) => {
        const btn = document.createElement("button");
        btn.className = "prompt-btn" + (idx === activePromptIdx ? " active" : "");
        btn.textContent = s.label;
        btn.onclick = () => {
          activePromptIdx = idx;
          renderPromptButtons();
          renderSample();
        };
        bar.appendChild(btn);
      });
    }

    function renderSample() {
      const sample = DATA.samples[activePromptIdx];
      document.getElementById("prompt-banner").innerHTML =
        `<strong>Prompt:</strong> <code>${escHtml(sample.prompt)}</code>`;

      const container = document.getElementById("cards-container");
      container.innerHTML = "";
      const order = ["v2", "v6c", "t2_v6b"];

      order.forEach((key) => {
        const meta = DATA.models[key];
        const res = sample.outputs[key];
        const badgeClass = key === "t2_v6b" ? "badge best" : (key === "v6c" ? "badge moe" : "badge");
        const fullText = res.text;
        const promptPart = fullText.startsWith(sample.prompt) ? sample.prompt : "";
        const genPart = promptPart ? fullText.slice(promptPart.length) : fullText;

        const card = document.createElement("div");
        card.className = "card";
        card.innerHTML = `
          <div class="card-head">
            <div class="card-title">${escHtml(meta.title)}</div>
            <span class="${badgeClass}">val_bpb ${meta.val_bpb}</span>
          </div>
          <div class="meta-line">${meta.budget} · ${meta.params} · KV ${meta.kv_comp}</div>
          <div class="meta-line" style="color:#6B7280;">${escHtml(meta.notes)}</div>
          <div class="completion">${promptPart ? `<span class="prompt-span">${escHtml(promptPart)}</span>` : ""}${escHtml(genPart)}</div>
        `;
        container.appendChild(card);
      });

      renderMoELayer();
    }

    function renderMoELayer() {
      const sample = DATA.samples[activePromptIdx];
      const layerIdx = parseInt(document.getElementById("layer-slider").value, 10);
      document.getElementById("layer-label").textContent = `Layer ${layerIdx}`;

      const moe = sample.v6c_moe;
      const layerObj = moe.layers[layerIdx];
      document.getElementById("layer-entropy").textContent =
        `Layer ${layerIdx} · norm_H = ${layerObj.norm_h.toFixed(4)}`;

      const flow = document.getElementById("token-flow");
      flow.innerHTML = moe.tokens.map((tok, i) => {
        const [e1, e2] = layerObj.top2[i];
        const [bg, fg] = EXPERT_COLORS[e1];
        const display = escHtml(tok).replace(/\n/g, "↵").replace(/ /g, "&nbsp;") || "&middot;";
        return `<span class="tok-pill" title="Token: ${escHtml(JSON.stringify(tok))} | Top-2 Experts: E${e1}, E${e2}" style="background:${bg};color:${fg};"><span>${display}</span><sub>E${e1}+E${e2}</sub></span>`;
      }).join("");

      const bars = document.getElementById("expert-bars");
      bars.innerHTML = layerObj.pcts.map((pct, eIdx) => {
        const [, fg] = EXPERT_COLORS[eIdx];
        const width = Math.min(pct * 3.0, 100.0).toFixed(1);
        return `
          <div class="bar-row">
            <span style="width:24px;font-weight:700;color:${fg};">E${eIdx}</span>
            <div class="bar-track"><div class="bar-fill" style="width:${width}%;background:${fg};opacity:0.8;"></div></div>
            <span style="width:44px;text-align:right;">${pct.toFixed(1)}%</span>
          </div>`;
      }).join("");
    }

    function renderKV() {
      const B = parseInt(document.getElementById("kv-batch").value, 10);
      const T = parseInt(document.getElementById("kv-ctx").value, 10);
      document.getElementById("kv-batch-val").textContent = B.toString();
      document.getElementById("kv-ctx-val").textContent = T.toLocaleString();

      const layers = 14;
      const bytesPerElem = 2; // fp16
      const configs = [
        { name: "MHA (v2, v4a, v6b)", elems: 512, comp: "1.0× baseline", color: "#4B5563" },
        { name: "GQA 8Q/2KV (v4b, v5a)", elems: 128, comp: "4.0× smaller", color: "#1E3A5F" },
        { name: "DeepSeek MLA (v5b, v5c, v6c)", elems: 80, comp: "6.4× smaller", color: "#1E5631" }
      ];
      const maxBytes = B * T * layers * 512 * bytesPerElem;

      const wrap = document.getElementById("kv-cards");
      wrap.innerHTML = configs.map((c) => {
        const totalBytes = B * T * layers * c.elems * bytesPerElem;
        const pct = (100 * totalBytes / maxBytes).toFixed(1);
        return `
          <div class="kv-card">
            <div style="font-size:13px;font-weight:600;color:#111827;">${c.name}</div>
            <div class="kv-val" style="color:${c.color};">${fmtMem(totalBytes)}</div>
            <div style="font-size:12px;color:#6B7280;margin-bottom:8px;">${c.comp} (${c.elems} elems/tok/layer)</div>
            <div class="bar-track"><div class="bar-fill" style="width:${pct}%;background:${c.color};"></div></div>
          </div>`;
      }).join("");
    }

    document.getElementById("layer-slider").addEventListener("input", renderMoELayer);
    document.getElementById("kv-batch").addEventListener("input", renderKV);
    document.getElementById("kv-ctx").addEventListener("input", renderKV);

    renderKV();
    fetch("./data.json")
      .then((r) => r.json())
      .then((d) => {
        DATA = d;
        renderPromptButtons();
        renderSample();
      })
      .catch((err) => {
        document.getElementById("prompt-banner").textContent =
          "Failed to load data.json: " + err;
      });
  </script>
</body>
</html>
"""


def main():
    p = argparse.ArgumentParser(description="Build and deploy the free HF Static Space for llm-evolution.")
    p.add_argument("--space-id", type=str, default="arsinghin/llm-evolution-arena")
    p.add_argument("--out-dir", type=Path, default=Path("space_static"))
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-upload", action="store_true", help="Only build static files locally")
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tok, models = load_assets()

    samples_payload = []
    for item in PROMPTS:
        prompt = item["prompt"]
        print(f"Generating completions for: {prompt!r}")
        prompt_ids = tok.encode(prompt).ids or [0]
        outputs = {}
        v6c_ids = prompt_ids

        for key in ("v2", "v6c", "t2_v6b"):
            ids, dt = sample_model(
                models[key],
                prompt_ids=prompt_ids,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                seed=args.seed,
            )
            if key == "v6c":
                v6c_ids = ids
            outputs[key] = {
                "text": tok.decode(ids),
                "tokens": len(ids),
                "tok_s_cpu": round(args.max_new_tokens / max(dt, 1e-6), 1),
            }

        moe_telemetry = capture_all_moe_layers(models["v6c"], tok, v6c_ids)
        samples_payload.append({
            "id": item["id"],
            "label": item["label"],
            "prompt": prompt,
            "outputs": outputs,
            "v6c_moe": moe_telemetry,
        })

    data_json = {
        "decode": {
            "max_new_tokens": args.max_new_tokens,
            "temperature": args.temperature,
            "top_k": args.top_k,
            "seed": args.seed,
        },
        "models": {
            k: {mk: mv for mk, mv in v.items() if mk not in ("module", "file")}
            for k, v in MODELS_META.items()
        },
        "samples": samples_payload,
    }

    (args.out_dir / "data.json").write_text(
        json.dumps(data_json, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (args.out_dir / "index.html").write_text(INDEX_HTML, encoding="utf-8")
    (args.out_dir / "README.md").write_text(SPACE_README, encoding="utf-8")
    print(f"Built static Space bundle in {args.out_dir}/ (data.json, index.html, README.md)")

    if args.no_upload:
        return

    api = HfApi()
    api.create_repo(
        repo_id=args.space_id,
        repo_type="space",
        space_sdk="static",
        exist_ok=True,
    )
    api.upload_folder(
        folder_path=str(args.out_dir),
        repo_id=args.space_id,
        repo_type="space",
        commit_message="Deploy free static llm-evolution 2019->2026 Arena",
    )
    print(f"\nLive Static Space is up at: https://huggingface.co/spaces/{args.space_id}")


if __name__ == "__main__":
    main()
