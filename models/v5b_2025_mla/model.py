import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def precompute_rope_cache(
    seq_len: int, rope_dim: int, base: float = 10000.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute cos/sin tables for decoupled RoPE (DeepSeek-V2/V3)."""
    assert rope_dim % 2 == 0, "rope_dim must be even for RoPE"
    inv_freq = 1.0 / (base ** (torch.arange(0, rope_dim, 2, dtype=torch.float32) / rope_dim))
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


class MultiHeadLatentAttention(nn.Module):
    """
    DeepSeek-V2/V3 Multi-Head Latent Attention (MLA) with decoupled RoPE:
    - Compresses KV into a 64-dim latent vector c_kv + 16-dim shared k_r (80 floats/token/layer)
    - 6.4x smaller inference KV-cache than MHA (512) and 1.6x smaller than GQA 8Q/2KV (128)
    - Reconstructs full 8-head K (16 nope + 16 rope = 32) and V (32) for SDPA
    """

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 8,
        d_c: int = 64,
        d_nope: int = 16,
        d_rope: int = 16,
        d_v: int = 32,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.d_c = d_c
        self.d_nope = d_nope
        self.d_rope = d_rope
        self.d_v = d_v
        self.q_head_dim = d_nope + d_rope
        self.dropout_p = dropout

        # Query projection (produces both nope and decoupled rope components)
        self.w_q = nn.Linear(d_model, n_heads * self.q_head_dim, bias=False)

        # Low-rank KV compression + RMSNorm on compressed latent
        self.w_dkv = nn.Linear(d_model, d_c, bias=False)
        self.norm_kv = nn.RMSNorm(d_c, eps=1e-6)
        self.w_uk = nn.Linear(d_c, n_heads * d_nope, bias=False)
        self.w_uv = nn.Linear(d_c, n_heads * d_v, bias=False)

        # Single shared decoupled RoPE key head across all query heads
        self.w_kr = nn.Linear(d_model, d_rope, bias=False)

        # Output projection
        self.w_o = nn.Linear(n_heads * d_v, d_model, bias=False)
        self.w_o._is_residual_proj = True
        self.resid_dropout = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.size()

        # Queries: split into content (nope) and positional (rope)
        q = self.w_q(x).view(bsz, seq_len, self.n_heads, self.q_head_dim).transpose(1, 2)
        q_nope, q_rope = torch.split(q, [self.d_nope, self.d_rope], dim=-1)

        # Compressed KV latent -> up-projected content K and full-rank V
        c_kv = self.norm_kv(self.w_dkv(x))
        k_nope = self.w_uk(c_kv).view(bsz, seq_len, self.n_heads, self.d_nope).transpose(1, 2)
        v = self.w_uv(c_kv).view(bsz, seq_len, self.n_heads, self.d_v).transpose(1, 2)

        # Shared decoupled RoPE key
        k_rope = self.w_kr(x).view(bsz, seq_len, 1, self.d_rope).transpose(1, 2)
        q_rope, k_rope = apply_rope(q_rope, k_rope, cos, sin)
        k_rope = k_rope.expand(-1, self.n_heads, -1, -1)

        # Reassemble full 32-dim Q and K heads
        q_full = torch.cat([q_nope, q_rope], dim=-1)
        k_full = torch.cat([k_nope, k_rope], dim=-1)

        out = F.scaled_dot_product_attention(
            q_full,
            k_full,
            v,
            attn_mask=None,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=True,
        )
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_heads * self.d_v)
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


class MLABlock(nn.Module):
    """Fused RMSNorm + Multi-Head Latent Attention + SwiGLU block."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_c: int,
        d_nope: int,
        d_rope: int,
        d_v: int,
        d_ff: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.norm1 = nn.RMSNorm(d_model, eps=1e-6)
        self.attn = MultiHeadLatentAttention(
            d_model=d_model,
            n_heads=n_heads,
            d_c=d_c,
            d_nope=d_nope,
            d_rope=d_rope,
            d_v=d_v,
            dropout=dropout,
        )
        self.norm2 = nn.RMSNorm(d_model, eps=1e-6)
        self.mlp = SwiGLUMLP(d_model, d_ff, dropout)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin)
        x = x + self.mlp(self.norm2(x))
        return x


class MLAModel2025(nn.Module):
    """
    v5b Ablation (2024-2025 DeepSeek Multi-Head Latent Attention):
    - Dense ~13.17M parameter match to v4a (MHA) and v4b (GQA)
    - Low-rank KV compression (d_c=64) + shared decoupled RoPE (d_rope=16) = 80 floats/token/layer
    - Reallocated KV savings into SwiGLU (d_ff=800) for 13,172,864 total params (+0.01% vs v4b)
    """

    def __init__(
        self,
        vocab_size: int = 8192,
        seq_len: int = 512,
        d_model: int = 256,
        n_heads: int = 8,
        d_c: int = 64,
        d_nope: int = 16,
        d_rope: int = 16,
        d_v: int = 32,
        d_ff: int = 800,
        n_layers: int = 14,
        dropout: float = 0.1,
        rope_base: float = 10000.0,
    ):
        super().__init__()
        self.n_layers = n_layers
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.emb_dropout = nn.Dropout(dropout)

        cos, sin = precompute_rope_cache(seq_len, d_rope, base=rope_base)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.blocks = nn.ModuleList(
            [
                MLABlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    d_c=d_c,
                    d_nope=d_nope,
                    d_rope=d_rope,
                    d_v=d_v,
                    d_ff=d_ff,
                    dropout=dropout,
                )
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


def build_model(vocab_size: int = 8192, seq_len: int = 512) -> MLAModel2025:
    return MLAModel2025(
        vocab_size=vocab_size,
        seq_len=seq_len,
        d_model=256,
        n_heads=8,
        d_c=64,
        d_nope=16,
        d_rope=16,
        d_v=32,
        d_ff=800,
        n_layers=14,
        dropout=0.1,
    )
