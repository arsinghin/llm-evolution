import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    """Explicit 2019 GPT-2 Multi-Head Causal Self-Attention (no FlashAttention/SDPA)."""

    def __init__(self, d_model: int, n_heads: int, seq_len: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.c_attn = nn.Linear(d_model, 3 * d_model)
        self.c_proj = nn.Linear(d_model, d_model)
        self.c_proj._is_residual_proj = True

        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        mask = torch.triu(torch.ones((seq_len, seq_len), dtype=torch.bool), diagonal=1)
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, d_model = x.size()

        q, k, v = self.c_attn(x).split(d_model, dim=2)
        q = q.view(bsz, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        k = k.view(bsz, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        v = v.view(bsz, seq_len, self.n_heads, self.d_k).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
        scores = scores.masked_fill(self.causal_mask[:seq_len, :seq_len], float("-inf"))

        attn = F.softmax(scores, dim=-1)
        attn = self.attn_dropout(attn)

        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        return self.resid_dropout(self.c_proj(out))


class GPT2MLP(nn.Module):
    """Two-layer GELU feed-forward network (tanh approximation from GPT-2)."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.c_fc = nn.Linear(d_model, d_ff)
        self.c_proj = nn.Linear(d_ff, d_model)
        self.c_proj._is_residual_proj = True
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.gelu(self.c_fc(x), approximate="tanh")
        return self.dropout(self.c_proj(x))


class GPT2Block(nn.Module):
    """Pre-LayerNorm Decoder block."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, seq_len: int, dropout: float = 0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, seq_len, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = GPT2MLP(d_model, d_ff, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class GPT2Model2019(nn.Module):
    """
    2019 GPT-2 Causal Decoder-Only Transformer.
    - Trains on all seq_len tokens for full autoregressive gradient density.
    - Evaluates strictly on targets[:, eval_prefix_len:] so val_bpb matches v1 Prefix LM.
    """

    def __init__(
        self,
        vocab_size: int = 8192,
        seq_len: int = 512,
        d_model: int = 256,
        n_heads: int = 8,
        d_ff: int = 1024,
        n_layers: int = 14,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.n_layers = n_layers
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(seq_len, d_model)
        self.emb_dropout = nn.Dropout(dropout)

        self.blocks = nn.ModuleList(
            [GPT2Block(d_model, n_heads, d_ff, seq_len, dropout) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(d_model)

        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # Weight tying

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            std = 0.02 / math.sqrt(2.0 * self.n_layers) if getattr(module, "_is_residual_proj", False) else 0.02
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        x: torch.Tensor,
        targets: torch.Tensor | None = None,
        eval_prefix_len: int = 256,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        bsz, seq_len = x.size()
        pos = torch.arange(0, seq_len, device=x.device, dtype=torch.long)

        h = self.emb_dropout(self.tok_emb(x) + self.pos_emb(pos))
        for block in self.blocks:
            h = block(h)
        h = self.ln_f(h)

        logits = self.lm_head(h)

        loss = None
        if targets is not None:
            if self.training:
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            else:
                eval_logits = logits[:, eval_prefix_len:, :]
                eval_targets = targets[:, eval_prefix_len:]
                loss = F.cross_entropy(
                    eval_logits.reshape(-1, eval_logits.size(-1)),
                    eval_targets.reshape(-1),
                )

        return logits, loss


def build_model(vocab_size: int = 8192, seq_len: int = 512) -> GPT2Model2019:
    return GPT2Model2019(
        vocab_size=vocab_size,
        seq_len=seq_len,
        d_model=256,
        n_heads=8,
        d_ff=1024,
        n_layers=14,
        dropout=0.1,
    )
