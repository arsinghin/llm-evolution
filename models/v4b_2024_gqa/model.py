import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def precompute_rope_cache(
    seq_len: int, head_dim: int, base: float = 10000.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute cos/sin tables for Rotary Position Embeddings (Su et al., 2021)."""
    assert head_dim % 2 == 0, "head_dim must be even for RoPE"
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    positions = torch.arange(seq_len, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos()[None, None, :, :]
    sin = emb.sin()[None, None, :, :]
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


class GQACausalSelfAttention(nn.Module):
    """Grouped-Query Attention (Ainslie et al., 2023) with RoPE and PyTorch SDPA."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        assert n_heads % n_kv_heads == 0, "n_heads must be divisible by n_kv_heads"
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_rep = n_heads // n_kv_heads
        self.head_dim = d_model // n_heads
        self.dropout_p = dropout

        self.w_q = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.w_k = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.w_v = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)
        self.w_o._is_residual_proj = True

        self.resid_dropout = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        bsz, seq_len, d_model = x.size()

        q = self.w_q(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.w_k(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.w_v(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q, k = apply_rope(q, k, cos, sin)

        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=True,
        )
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        return self.resid_dropout(self.w_o(out))


class SwiGLUMLP(nn.Module):
    """Bias-free SwiGLU gated feed-forward network."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.w_down._is_residual_proj = True
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gated = F.silu(self.w_gate(x)) * self.w_up(x)
        return self.dropout(self.w_down(gated))


class GQABlock(nn.Module):
    """Llama 3 / Mistral style block: fused nn.RMSNorm + GQA SDPA + SwiGLU."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        d_ff: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.norm1 = nn.RMSNorm(d_model, eps=1e-6)
        self.attn = GQACausalSelfAttention(d_model, n_heads, n_kv_heads, dropout)
        self.norm2 = nn.RMSNorm(d_model, eps=1e-6)
        self.mlp = SwiGLUMLP(d_model, d_ff, dropout)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin)
        x = x + self.mlp(self.norm2(x))
        return x


class GQAModel2024(nn.Module):
    """
    v4b Ablation (2023-2024 Llama 3 / Mistral Era):
    - Grouped-Query Attention (8 Q heads / 2 KV heads = 4x KV-cache compression)
    - Reallocated KV savings into SwiGLU (d_ff=816) for exact 13,171,968 param match with v4a & v3c
    - Fused nn.RMSNorm + PyTorch SDPA (identical to v4a)
    """

    def __init__(
        self,
        vocab_size: int = 8192,
        seq_len: int = 512,
        d_model: int = 256,
        n_heads: int = 8,
        n_kv_heads: int = 2,
        d_ff: int = 816,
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
            [
                GQABlock(d_model, n_heads, n_kv_heads, d_ff, dropout)
                for _ in range(n_layers)
            ]
        )
        self.norm_f = nn.RMSNorm(d_model, eps=1e-6)

        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # Weight tying

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            std = (
                0.02 / math.sqrt(2.0 * self.n_layers)
                if getattr(module, "_is_residual_proj", False)
                else 0.02
            )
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


def build_model(vocab_size: int = 8192, seq_len: int = 512) -> GQAModel2024:
    return GQAModel2024(
        vocab_size=vocab_size,
        seq_len=seq_len,
        d_model=256,
        n_heads=8,
        n_kv_heads=2,
        d_ff=816,
        n_layers=14,
        dropout=0.1,
    )
