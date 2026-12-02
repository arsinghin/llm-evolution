import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalPositionalEncoding(nn.Module):
    """Fixed sinusoidal positional encodings from Vaswani et al. (2017), Section 3.5."""

    def __init__(self, d_model: int, max_len: int = 2048):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1), :].to(dtype=x.dtype)


class MultiHeadAttention(nn.Module):
    """Explicit 2017 Multi-Head Scaled Dot-Product Attention (no FlashAttention/SDPA)."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.attn_dropout = nn.Dropout(dropout)

    def forward(
        self,
        q_in: torch.Tensor,
        k_in: torch.Tensor,
        v_in: torch.Tensor,
        causal: bool = False,
    ) -> torch.Tensor:
        bsz, t_q, d_model = q_in.size()
        t_k = k_in.size(1)

        q = self.w_q(q_in).view(bsz, t_q, self.n_heads, self.d_k).transpose(1, 2)
        k = self.w_k(k_in).view(bsz, t_k, self.n_heads, self.d_k).transpose(1, 2)
        v = self.w_v(v_in).view(bsz, t_k, self.n_heads, self.d_k).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)

        if causal:
            mask = torch.triu(
                torch.ones((t_q, t_k), device=q_in.device, dtype=torch.bool), diagonal=1
            )
            scores = scores.masked_fill(mask, float("-inf"))

        attn = F.softmax(scores, dim=-1)
        attn = self.attn_dropout(attn)

        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(bsz, t_q, d_model)
        return self.w_o(out)


class PositionwiseFeedForward(nn.Module):
    """Two-layer ReLU feed-forward network from Section 3.3."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.dropout(F.relu(self.fc1(x))))


class EncoderLayer(nn.Module):
    """Original Post-LayerNorm Encoder block."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm1(x + self.dropout(self.self_attn(x, x, x, causal=False)))
        x = self.norm2(x + self.dropout(self.ffn(x)))
        return x


class DecoderLayer(nn.Module):
    """Original Post-LayerNorm Decoder block with causal self-attention and cross-attention."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, enc_out: torch.Tensor) -> torch.Tensor:
        x = self.norm1(x + self.dropout(self.self_attn(x, x, x, causal=True)))
        x = self.norm2(x + self.dropout(self.cross_attn(x, enc_out, enc_out, causal=False)))
        x = self.norm3(x + self.dropout(self.ffn(x)))
        return x


class VaswaniTransformer2017(nn.Module):
    """
    2017 Vaswani Encoder-Decoder Transformer adapted for Prefix Language Modeling.
    - Encoder processes prefix tokens x[:, :eval_prefix_len] bidirectionally.
    - Decoder processes suffix tokens x[:, eval_prefix_len:] causally with cross-attention.
    - Loss is computed strictly on targets[:, eval_prefix_len:] for apples-to-apples val_bpb.
    """

    def __init__(
        self,
        vocab_size: int = 8192,
        seq_len: int = 512,
        d_model: int = 256,
        n_heads: int = 8,
        d_ff: int = 1024,
        n_enc_layers: int = 6,
        n_dec_layers: int = 6,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_enc = SinusoidalPositionalEncoding(d_model, max_len=seq_len)
        self.emb_dropout = nn.Dropout(dropout)

        self.encoder = nn.ModuleList(
            [EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_enc_layers)]
        )
        self.decoder = nn.ModuleList(
            [DecoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_dec_layers)]
        )

        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        # Weight tying (Vaswani et al., 2017, Section 3.4)
        self.lm_head.weight = self.tok_emb.weight

        self._init_weights()

    def _init_weights(self) -> None:
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(
        self,
        x: torch.Tensor,
        targets: torch.Tensor | None = None,
        eval_prefix_len: int = 256,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        src = x[:, :eval_prefix_len]
        tgt = x[:, eval_prefix_len:]

        enc = self.emb_dropout(self.pos_enc(self.tok_emb(src) * math.sqrt(self.d_model)))
        for layer in self.encoder:
            enc = layer(enc)

        dec = self.emb_dropout(self.pos_enc(self.tok_emb(tgt) * math.sqrt(self.d_model)))
        for layer in self.decoder:
            dec = layer(dec, enc)

        logits = self.lm_head(dec)

        loss = None
        if targets is not None:
            tgt_y = targets[:, eval_prefix_len:]
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt_y.reshape(-1))

        return logits, loss


def build_model(vocab_size: int = 8192, seq_len: int = 512) -> VaswaniTransformer2017:
    return VaswaniTransformer2017(
        vocab_size=vocab_size,
        seq_len=seq_len,
        d_model=256,
        n_heads=8,
        d_ff=1024,
        n_enc_layers=6,
        n_dec_layers=6,
        dropout=0.1,
    )
