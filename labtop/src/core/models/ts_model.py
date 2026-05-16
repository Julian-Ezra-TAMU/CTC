import torch
import torch.nn as nn
import torch.nn.functional as F
from core.models.our_model import TripletCfg, TripletEncoder, TimeAwareRoPE


class CausalTSBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, window_size=None):
        super().__init__()
        assert embed_dim % num_heads == 0

        self.num_heads   = num_heads
        self.head_dim    = embed_dim // num_heads
        self.window_size = window_size

        self.qkv      = nn.Linear(embed_dim, 3 * embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.rope     = TimeAwareRoPE(self.head_dim)
        self.ln1      = nn.LayerNorm(embed_dim)
        self.ln2      = nn.LayerNorm(embed_dim)
        self.mlp      = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.GELU(),
            nn.Linear(4 * embed_dim, embed_dim),
        )

    def _build_attn_bias(self, L, device, dtype, padding_mask):
        # causal mask: position i cannot attend to j > i
        bias = torch.zeros(L, L, device=device, dtype=dtype)
        bias = bias.masked_fill(torch.triu(torch.ones(L, L, device=device, dtype=torch.bool), diagonal=1), float("-inf"))

        # window mask: position i cannot attend to j < i - window_size + 1
        if self.window_size is not None:
            positions = torch.arange(L, device=device)
            too_far = (positions.unsqueeze(0) - positions.unsqueeze(1)) >= self.window_size
            bias = bias.masked_fill(too_far, float("-inf"))

        # padding mask: padded key positions are -inf for all queries
        # use masked_fill to avoid 0.0 * (-inf) = NaN
        if padding_mask is not None:
            pad_bias = torch.zeros(padding_mask.shape[0], 1, 1, L, device=device, dtype=dtype)
            pad_bias = pad_bias.masked_fill(~padding_mask.bool().unsqueeze(1).unsqueeze(2), float("-inf"))
            bias = bias.unsqueeze(0).unsqueeze(0) + pad_bias

        return bias

    def forward(self, x, time_series, padding_mask=None):
        B, L, _ = x.shape

        h   = self.ln1(x)
        qkv = self.qkv(h).view(B, L, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        q, k = self.rope(q, k, time_series.unsqueeze(1))

        attn_bias = self._build_attn_bias(L, x.device, x.dtype, padding_mask)

        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, L, -1)

        x = x + self.out_proj(attn_out)
        x = x + self.mlp(self.ln2(x))
        return x


class TSRegressorModel(nn.Module):
    """
    Autoregressive TS encoder for value prediction.

    Input: [ctx_0, ..., ctx_N, query]  (query value masked to 0.0)
    Causal attention lets the query attend to all context events.
    RoPE encodes time deltas directly into attention.
    Regression head runs on the query position output.
    """

    def __init__(self, num_codes, token_dim, n_heads, n_layers, window_size=None):
        super().__init__()

        triplet_cfg  = TripletCfg(token_dim=token_dim, vocab_size=num_codes)
        self.encoder = TripletEncoder(triplet_cfg)

        self.blocks = nn.ModuleList([
            CausalTSBlock(token_dim, n_heads, window_size=window_size) for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(token_dim)

        self.head = nn.Sequential(
            nn.Linear(token_dim, token_dim // 2),
            nn.GELU(),
            nn.Linear(token_dim // 2, 1),
        )

    def forward(self, code, numeric_value, time_delta_days, numeric_value_mask,
                static_mask, time_values, ts_attn_mask, query_idx):
        batch = {
            "code": code, "numeric_value": numeric_value,
            "time_delta_days": time_delta_days,
            "numeric_value_mask": numeric_value_mask,
            "static_mask": static_mask,
        }
        x = self.encoder.get_embedding(batch, add_cls=False)

        time_values = time_values.clamp(min=0.0)

        for blk in self.blocks:
            x = blk(x, time_series=time_values, padding_mask=ts_attn_mask)

        x = self.ln_f(x)

        # extract query position output
        B = x.size(0)
        query_out = x[torch.arange(B, device=x.device), query_idx]

        return self.head(query_out).squeeze(-1)


class TSClassifierModel(nn.Module):
    """
    Same causal TS encoder as TSRegressorModel, but with a CORAL ordinal head
    for 3-class severity classification (low / normal / high).

    Output: (B, n_classes-1) logits — one per cumulative binary task.
    Prediction: (sigmoid(logits) > 0.5).sum(-1)  →  0, 1, or 2.
    Loss: binary_cross_entropy_with_logits over the K-1 ordinal targets.

    Per-lab bias: a learned offset per code_id lets each lab maintain its own
    class prior (e.g. hemoglobin is typically low in ICU), while the shared
    head provides the context-driven adjustment on top.
    """

    def __init__(self, num_codes, token_dim, n_heads, n_layers, n_classes=3, window_size=None):
        super().__init__()

        triplet_cfg  = TripletCfg(token_dim=token_dim, vocab_size=num_codes)
        self.encoder = TripletEncoder(triplet_cfg)

        self.blocks = nn.ModuleList([
            CausalTSBlock(token_dim, n_heads, window_size=window_size) for _ in range(n_layers)
        ])
        self.ln_f      = nn.LayerNorm(token_dim)
        self.n_classes = n_classes

        # CORAL head: K-1 binary classifiers sharing the same hidden layer
        self.head = nn.Sequential(
            nn.Linear(token_dim, token_dim // 2),
            nn.GELU(),
            nn.Linear(token_dim // 2, n_classes - 1),
        )

        # Per-lab bias: initialised to zero, quickly learns each lab's class prior
        self.lab_bias = nn.Embedding(num_codes, n_classes - 1)
        nn.init.zeros_(self.lab_bias.weight)

    def forward(self, code, numeric_value, time_delta_days, numeric_value_mask,
                static_mask, time_values, ts_attn_mask, query_idx, target_code=None):
        batch = {
            "code": code, "numeric_value": numeric_value,
            "time_delta_days": time_delta_days,
            "numeric_value_mask": numeric_value_mask,
            "static_mask": static_mask,
        }
        x = self.encoder.get_embedding(batch, add_cls=False)

        time_values = time_values.clamp(min=0.0)

        for blk in self.blocks:
            x = blk(x, time_series=time_values, padding_mask=ts_attn_mask)

        x = self.ln_f(x)

        B = x.size(0)
        query_out = x[torch.arange(B, device=x.device), query_idx]

        logits = self.head(query_out)  # (B, n_classes-1)
        if target_code is not None:
            logits = logits + self.lab_bias(target_code)
        return logits
