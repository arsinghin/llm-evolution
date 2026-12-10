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
    """DeepSeek-V2/V3 Multi-Head Latent Attention (MLA) with decoupled RoPE (6.4x KV compression)."""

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

        self.w_q = nn.Linear(d_model, n_heads * self.q_head_dim, bias=False)
        self.w_dkv = nn.Linear(d_model, d_c, bias=False)
        self.norm_kv = nn.RMSNorm(d_c, eps=1e-6)
        self.w_uk = nn.Linear(d_c, n_heads * d_nope, bias=False)
        self.w_uv = nn.Linear(d_c, n_heads * d_v, bias=False)
        self.w_kr = nn.Linear(d_model, d_rope, bias=False)
        self.w_o = nn.Linear(n_heads * d_v, d_model, bias=False)
        self.w_o._is_residual_proj = True
        self.resid_dropout = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.size()

        q = self.w_q(x).view(bsz, seq_len, self.n_heads, self.q_head_dim).transpose(1, 2)
        q_nope, q_rope = torch.split(q, [self.d_nope, self.d_rope], dim=-1)

        c_kv = self.norm_kv(self.w_dkv(x))
        k_nope = self.w_uk(c_kv).view(bsz, seq_len, self.n_heads, self.d_nope).transpose(1, 2)
        v = self.w_uv(c_kv).view(bsz, seq_len, self.n_heads, self.d_v).transpose(1, 2)

        k_rope = self.w_kr(x).view(bsz, seq_len, 1, self.d_rope).transpose(1, 2)
        q_rope, k_rope = apply_rope(q_rope, k_rope, cos, sin)
        k_rope = k_rope.expand(-1, self.n_heads, -1, -1)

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
    DeepSeek-V3 Fine-Grained Sparse MoE with auxiliary-loss-free load balancing
    and accumulated routing telemetry for proving zero expert collapse.
    """

    def __init__(
        self,
        d_model: int,
        d_ff_shared: int = 256,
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
        self.register_buffer("expert_bias", torch.zeros(n_routed, dtype=torch.float32))
        self.register_buffer(
            "accum_counts", torch.zeros(n_routed, dtype=torch.float64), persistent=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, d_model = x.size()
        x_flat = x.reshape(-1, d_model)

        out = self.shared_expert(x_flat)

        router_logits = self.router(x_flat).float()
        raw_scores = torch.sigmoid(router_logits)
        biased_scores = raw_scores + self.expert_bias

        _, topk_idx = torch.topk(biased_scores, k=self.top_k, dim=-1)
        topk_weights = raw_scores.gather(1, topk_idx)
        topk_weights = (topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-6)).to(
            dtype=x.dtype
        )

        if self.training:
            with torch.no_grad():
                counts = torch.bincount(
                    topk_idx.reshape(-1), minlength=self.n_routed
                ).float()
                self.accum_counts.add_(counts.double())
                avg_load = counts.mean()
                self.expert_bias.add_(
                    self.bias_update_speed * torch.sign(avg_load - counts)
                )

        routed_out = torch.zeros_like(out)
        for expert_id, expert in enumerate(self.experts):
            token_idx, slot_idx = (topk_idx == expert_id).nonzero(as_tuple=True)
            if token_idx.numel() == 0:
                continue
            expert_in = x_flat.index_select(0, token_idx)
            expert_out = expert(expert_in) * topk_weights[token_idx, slot_idx].unsqueeze(-1)
            routed_out.index_add_(0, token_idx, expert_out.to(dtype=routed_out.dtype))

        return (out + routed_out).view(bsz, seq_len, d_model)


class DeepSeekV3Block(nn.Module):
    """Fused RMSNorm + MLA (6.4x KV compression) + Fine-Grained Sparse MoE."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_c: int,
        d_nope: int,
        d_rope: int,
        d_v: int,
        d_ff_shared: int,
        d_ff_routed: int,
        n_routed: int,
        top_k: int,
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


class DeepSeekV3Mini2025(nn.Module):
    """
    v5c Capstone (2025 DeepSeek-V3 Mini):
    - Multi-Head Latent Attention (d_c=64, d_rope=16 -> 6.4x KV-cache compression)
    - Fine-Grained Sparse MoE (1 shared d_ff=256 + 8 routed d_ff=272, top-2 active)
    - Active params/token: 13,201,536 (+0.22% vs v4a/v4b) | Total params: 30,748,800 (2.33x capacity)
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
        d_ff_shared: int = 256,
        d_ff_routed: int = 272,
        n_routed: int = 8,
        top_k: int = 2,
        n_layers: int = 14,
        dropout: float = 0.1,
        rope_base: float = 10000.0,
    ):
        super().__init__()
        self.n_layers = n_layers
        self.n_routed = n_routed
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.emb_dropout = nn.Dropout(dropout)

        cos, sin = precompute_rope_cache(seq_len, d_rope, base=rope_base)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.blocks = nn.ModuleList(
            [
                DeepSeekV3Block(
                    d_model=d_model,
                    n_heads=n_heads,
                    d_c=d_c,
                    d_nope=d_nope,
                    d_rope=d_rope,
                    d_v=d_v,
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

    @torch.no_grad()
    def get_router_stats(self, reset: bool = True) -> dict | None:
        """Aggregate expert load-balance telemetry across all 14 MoE layers."""
        layer_entropies = []
        min_loads = []
        max_loads = []
        max_biases = []
        per_expert_global = torch.zeros(self.n_routed, dtype=torch.float64)

        for block in self.blocks:
            counts = block.moe.accum_counts.detach().cpu()
            total = float(counts.sum().item())
            if total <= 0.0:
                continue
            probs = counts / total
            per_expert_global += counts
            min_loads.append(float(probs.min().item()) * 100.0)
            max_loads.append(float(probs.max().item()) * 100.0)
            ent = -float((probs * (probs + 1e-12).log()).sum().item())
            layer_entropies.append(ent / math.log(self.n_routed))
            max_biases.append(float(block.moe.expert_bias.detach().abs().max().item()))
            if reset:
                block.moe.accum_counts.zero_()

        if not layer_entropies:
            return None

        global_probs = (per_expert_global / per_expert_global.sum()).tolist()
        return {
            "ideal_load_pct": round(100.0 / self.n_routed, 2),
            "min_load_pct": round(min(min_loads), 2),
            "max_load_pct": round(max(max_loads), 2),
            "norm_entropy": round(sum(layer_entropies) / len(layer_entropies), 4),
            "max_abs_bias": round(max(max_biases), 4),
            "global_expert_pct": [round(p * 100.0, 2) for p in global_probs],
        }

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


def build_model(vocab_size: int = 8192, seq_len: int = 512) -> DeepSeekV3Mini2025:
    return DeepSeekV3Mini2025(
        vocab_size=vocab_size,
        seq_len=seq_len,
        d_model=256,
        n_heads=8,
        d_c=64,
        d_nope=16,
        d_rope=16,
        d_v=32,
        d_ff_shared=256,
        d_ff_routed=272,
        n_routed=8,
        top_k=2,
        n_layers=14,
        dropout=0.1,
    )
