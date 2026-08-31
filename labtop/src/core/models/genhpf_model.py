"""
GenHPF-style bidirectional event encoder for 3-class lab severity classification.

Key difference from TSClassifierModel: bidirectional (no causal masking),
so all context events are visible in both directions. Uses per-event triplet
encoding (code + value + time) with standard scaled dot-product attention.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class _EventEncoder(nn.Module):
    """Encode each (code, value, time) triplet → embed_dim."""
    def __init__(self, vocab_size: int, embed_dim: int):
        super().__init__()
        self.code_emb  = nn.Embedding(vocab_size, embed_dim)
        self.val_proj  = nn.Linear(1, embed_dim)
        self.time_proj = nn.Linear(1, embed_dim)
        self.ln        = nn.LayerNorm(embed_dim)

    def forward(self, code, value, time, val_mask):
        # time: log1p transform to handle large day values
        log_time = torch.log1p(time.float().clamp(min=0.0)).unsqueeze(-1)  # (B, L, 1)
        e = (
            self.code_emb(code)
            + self.val_proj(value.unsqueeze(-1)) * val_mask.unsqueeze(-1)
            + self.time_proj(log_time)
        )
        return self.ln(e)  # (B, L, D)


class _BidirBlock(nn.Module):
    """Bidirectional transformer block — no causal or window masking."""
    def __init__(self, embed_dim: int, num_heads: int):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.ln1  = nn.LayerNorm(embed_dim)
        self.ln2  = nn.LayerNorm(embed_dim)
        self.mlp  = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.GELU(),
            nn.Linear(4 * embed_dim, embed_dim),
        )

    def forward(self, x, key_padding_mask=None):
        h = self.ln1(x)
        attn_out, _ = self.attn(h, h, h, key_padding_mask=key_padding_mask)
        x = x + attn_out
        x = x + self.mlp(self.ln2(x))
        return x


class GenHPFClassifier(nn.Module):
    """
    GenHPF-style bidirectional classifier for lab severity prediction.

    All context events attend to each other without causal restriction.
    The query position's final embedding is fed into a 3-class head.
    """
    def __init__(self, num_codes: int, embed_dim: int = 128,
                 num_heads: int = 4, n_layers: int = 2, n_classes: int = 3):
        super().__init__()
        self.event_encoder = _EventEncoder(num_codes, embed_dim)
        self.blocks = nn.ModuleList([
            _BidirBlock(embed_dim, num_heads) for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(embed_dim)
        self.head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Linear(embed_dim // 2, n_classes),
        )

    def forward(self, code, numeric_value, time_delta_days, numeric_value_mask,
                static_mask, time_values, ts_attn_mask, query_idx, target_code=None):
        x = self.event_encoder(code, numeric_value, time_delta_days, numeric_value_mask)

        # key_padding_mask: True = padded position (nn.MultiheadAttention convention)
        key_pad = (ts_attn_mask == 0)

        for blk in self.blocks:
            x = blk(x, key_padding_mask=key_pad)

        x = self.ln_f(x)

        B = x.size(0)
        query_out = x[torch.arange(B, device=x.device), query_idx]
        return self.head(query_out)  # (B, n_classes)
