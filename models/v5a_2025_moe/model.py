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
    """Grouped-Query Attention (8 Q heads / 2 KV heads) with RoPE and SDPA (identical to v4b)."""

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


class SwiGLUExpert(nn.Module):
    """Single bias-free SwiGLU expert."""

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


class DeepSeekMoE(nn.Module):
    """
    DeepSeek-V3 style Sparse Mixture-of-Experts:
    - 1 shared always-on expert + n_routed fine-grained experts (top_k active)
    - Sigmoid affinity gating normalized across selected top-k experts
    - Auxiliary-loss-free load balancing via online expert_bias updates
    """

    def __init__(
        self,
        d_model: int,
        d_ff_shared: int = 272,
        d_ff_routed: int = 272,
        n_routed: int = 8,
        top_k: int = 2,
        dropout: float = 0.1,
        bias_update_speed: float = 1e-3,
    ):
        super().__init__()
        self.n_routed = n_routed
        self.top_k = top_k
        self.bias_update_speed = bias_update_speed

        self.router = nn.Linear(d_model, n_routed, bias=False)
        self.shared_expert = SwiGLUExpert(d_model, d_ff_shared, dropout)
        self.experts = nn.ModuleList(
            [SwiGLUExpert(d_model, d_ff_routed, dropout) for _ in range(n_routed)]
        )
        # Persistent non-trainable bias for auxiliary-loss-free load balancing
        self.register_buffer("expert_bias", torch.zeros(n_routed, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, d_model = x.size()
        x_flat = x.reshape(-1, d_model)

        # Shared expert processes every token
        out = self.shared_expert(x_flat)

        # Compute routing affinities in fp32 for stability
        router_logits = self.router(x_flat).float()
        raw_scores = torch.sigmoid(router_logits)
        biased_scores = raw_scores + self.expert_bias

        _, topk_idx = torch.topk(biased_scores, k=self.top_k, dim=-1)
        topk_weights = raw_scores.gather(1, topk_idx)
        topk_weights = (topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-6)).to(
            dtype=x.dtype
        )

        # Online auxiliary-loss-free bias update during training
        if self.training:
            with torch.no_grad():
                counts = torch.bincount(
                    topk_idx.reshape(-1), minlength=self.n_routed
                ).float()
                avg_load = counts.mean()
                self.expert_bias.add_(
                    self.bias_update_speed * torch.sign(avg_load - counts)
                )

        # Sparse token dispatch across routed experts
        routed_out = torch.zeros_like(out)
        for expert_id, expert in enumerate(self.experts):
            token_idx, slot_idx = (topk_idx == expert_id).nonzero(as_tuple=True)
            if token_idx.numel() == 0:
                continue
            expert_in = x_flat.index_select(0, token_idx)
            expert_out = expert(expert_in) * topk_weights[token_idx, slot_idx].unsqueeze(-1)
            routed_out.index_add_(0, token_idx, expert_out.to(dtype=routed_out.dtype))

        return (out + routed_out).view(bsz, seq_len, d_model)


class MoEBlock(nn.Module):
    """Fused RMSNorm + GQA SDPA + DeepSeek-V3 Sparse MoE block."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        d_ff_shared: int,
        d_ff_routed: int,
        n_routed: int,
        top_k: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.norm1 = nn.RMSNorm(d_model, eps=1e-6)
        self.attn = GQACausalSelfAttention(d_model, n_heads, n_kv_heads, dropout)
        self.norm2 = nn.RMSNorm(d_model, eps=1e-6)
        self.moe = DeepSeekMoE(
            d_model=d_model,
            d_ff_shared=d_ff_shared,
            d_ff_routed=d_ff_routed,
            n_routed=n_routed,
            top_k=top_k,
            dropout=dropout,
        )

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin)
        x = x + self.moe(self.norm2(x))
        return x


class MoEModel2025(nn.Module):
    """
    v5a Ablation (2024-2025 DeepSeek-V3 Sparse MoE Era):
    - Built on v4b GQA (8 Q / 2 KV) + fused nn.RMSNorm + SDPA backbone
    - 1 shared expert + 8 routed experts (top-2 active, d_ff=272 each)
    - Active params/token: 13,200,640 (+0.22% vs v4b) | Total params: 30,747,904 (2.33x capacity)
    """

    def __init__(
        self,
        vocab_size: int = 8192,
        seq_len: int = 512,
        d_model: int = 256,
        n_heads: int = 8,
        n_kv_heads: int = 2,
        d_ff_shared: int = 272,
        d_ff_routed: int = 272,
        n_routed: int = 8,
        top_k: int = 2,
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
                MoEBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    n_kv_heads=n_kv_heads,
                    d_ff_shared=d_ff_shared,
                    d_ff_routed=d_ff_routed,
                    n_routed=n_routed,
                    top_k=top_k,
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


def build_model(vocab_size: int = 8192, seq_len: int = 512) -> MoEModel2025:
    return MoEModel2025(
        vocab_size=vocab_size,
        seq_len=seq_len,
        d_model=256,
        n_heads=8,
        n_kv_heads=2,
        d_ff_shared=272,
        d_ff_routed=272,
        n_routed=8,
        top_k=2,
        n_layers=14,
        dropout=0.1,
    )
