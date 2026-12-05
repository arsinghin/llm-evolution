import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (Zhang & Sennrich, 2019)."""

    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute RMS in fp32 for numerical stability under mixed precision
        norm = x.float().pow(2).mean(dim=-1, keepdim=True)
        out = x * torch.rsqrt(norm + self.eps).to(dtype=x.dtype)
        return out * self.weight


def precompute_rope_cache(
    seq_len: int, head_dim: int, base: float = 10000.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute cos/sin tables for Rotary Position Embeddings (Su et al., 2021)."""
    assert head_dim % 2 == 0, "head_dim must be even for RoPE"
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    positions = torch.arange(seq_len, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)  # (seq_len, head_dim // 2)
    emb = torch.cat((freqs, freqs), dim=-1)   # (seq_len, head_dim)
    cos = emb.cos()[None, None, :, :]         # (1, 1, seq_len, head_dim)
    sin = emb.sin()[None, None, :, :]         # (1, 1, seq_len, head_dim)
    return cos, sin


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rope(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    seq_len = q.size(2)
    cos = cos[:, :, :seq_len, :].to(dtype=q.dtype)
    sin = sin[:, :, :seq_len, :].to(dtype=q.dtype)
    q_rot = (q * cos) + (rotate_half(q) * sin)
    k_rot = (k * cos) + (rotate_half(k) * sin)
    return q_rot, k_rot


class RoPECausalSelfAttention(nn.Module):
    """Explicit Multi-Head Causal Self-Attention with RoPE applied to Q and K."""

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

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        bsz, seq_len, d_model = x.size()

        q, k, v = self.c_attn(x).split(d_model, dim=2)
        q = q.view(bsz, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        k = k.view(bsz, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        v = v.view(bsz, seq_len, self.n_heads, self.d_k).transpose(1, 2)

        q, k = apply_rope(q, k, cos, sin)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
        scores = scores.masked_fill(self.causal_mask[:seq_len, :seq_len], float("-inf"))

        attn = F.softmax(scores, dim=-1)
        attn = self.attn_dropout(attn)

        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        return self.resid_dropout(self.c_proj(out))


class GPT2MLP(nn.Module):
    """Unchanged from v2/v3a (two-layer GELU FFN) to isolate RMSNorm."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.c_fc = nn.Linear(d_model, d_ff)
        self.c_proj = nn.Linear(d_ff, d_model)
        self.c_proj._is_residual_proj = True
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.gelu(self.c_fc(x), approximate="tanh")
        return self.dropout(self.c_proj(x))


class RMSNormBlock(nn.Module):
    """Pre-RMSNorm Decoder block with RoPE attention."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, seq_len: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = RoPECausalSelfAttention(d_model, n_heads, seq_len, dropout)
        self.norm2 = RMSNorm(d_model)
        self.mlp = GPT2MLP(d_model, d_ff, dropout)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin)
        x = x + self.mlp(self.norm2(x))
        return x


class RMSNormModel2022(nn.Module):
    """
    v3b Ablation: v3a (RoPE) with all LayerNorms replaced by RMSNorm.
    GELU, linear biases, and explicit O(N^2) attention remain unchanged.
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
        rope_base: float = 10000.0,
    ):
        super().__init__()
        self.n_layers = n_layers
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.emb_dropout = nn.Dropout(dropout)

        cos, sin = precompute_rope_cache(seq_len, d_model // n_heads, base=rope_base)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.blocks = nn.ModuleList(
            [RMSNormBlock(d_model, n_heads, d_ff, seq_len, dropout) for _ in range(n_layers)]
        )
        self.norm_f = RMSNorm(d_model)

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
        h = self.emb_dropout(self.tok_emb(x))
        for block in self.blocks:
            h = block(h, self.rope_cos, self.rope_sin)
        h = self.norm_f(h)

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


def build_model(vocab_size: int = 8192, seq_len: int = 512) -> RMSNormModel2022:
    return RMSNormModel2022(
        vocab_size=vocab_size,
        seq_len=seq_len,
        d_model=256,
        n_heads=8,
        d_ff=1024,
        n_layers=14,
        dropout=0.1,
    )
