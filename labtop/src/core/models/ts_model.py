import torch
import torch.nn as nn
import torch.nn.functional as F
from core.models.ctc_encoder import TripletCfg, TripletEncoder, TimeAwareRoPE


def _layer_window(layer_idx: int, n_layers: int, window_size, full_attn_every_n: int):
    """Return window_size for a given layer under the hybrid attention pattern.

    full_attn_every_n=0  → all layers use window_size (pure windowed or pure full)
    full_attn_every_n=N  → every N-th layer (1-indexed) and the last layer use
                           full attention (window_size=None); the rest use window_size.
    """
    if not full_attn_every_n or window_size is None:
        return window_size
    is_global = (layer_idx == n_layers - 1) or ((layer_idx + 1) % full_attn_every_n == 0)
    return None if is_global else window_size


class CausalTSBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, window_size=None, use_rope=True, rope_base: float = 10000.0):
        super().__init__()
        assert embed_dim % num_heads == 0

        self.num_heads   = num_heads
        self.head_dim    = embed_dim // num_heads
        self.window_size = window_size
        self.use_rope    = use_rope

        self.qkv      = nn.Linear(embed_dim, 3 * embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.rope     = TimeAwareRoPE(self.head_dim, base=rope_base) if use_rope else None
        self.ln1      = nn.LayerNorm(embed_dim)
        self.ln2      = nn.LayerNorm(embed_dim)
        self.mlp      = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.GELU(),
            nn.Linear(4 * embed_dim, embed_dim),
        )

    def _full_attn(self, q, k, v, padding_mask):
        """O(L²) causal attention via F.scaled_dot_product_attention (Flash Attention 2)."""
        if padding_mask is not None:
            # Combine causal mask + padding mask into a single additive mask
            B, H, L, D = q.shape
            causal = torch.triu(
                torch.full((L, L), float("-inf"), device=q.device, dtype=q.dtype), diagonal=1
            )
            pad = torch.zeros(B, 1, 1, L, device=q.device, dtype=q.dtype)
            pad.masked_fill_(~padding_mask.bool().unsqueeze(1).unsqueeze(2), float("-inf"))
            attn_mask = causal.unsqueeze(0).unsqueeze(0) + pad
            return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)

    def _windowed_attn(self, q, k, v, padding_mask):
        """
        True causal sliding-window attention: every position i attends to exactly
        the W most recent positions [max(0, i-W+1), i].  O(L * W) memory.

        Processed in non-overlapping chunks of W queries; for each chunk the key
        context starts at max(0, chunk_start - W + 1) so the first query in the
        chunk can see W keys.  A per-element window mask then trims keys that are
        more than W-1 steps in the past for later queries in the chunk.
        """
        B, H, L, D = q.shape
        W   = self.window_size
        out = torch.zeros(B, H, L, D, device=q.device, dtype=q.dtype)

        for start in range(0, L, W):
            end       = min(start + W, L)
            # true sliding: first query in chunk needs to see back W-1 positions
            ctx_start = max(0, start - W + 1)

            q_chunk = q[:, :, start:end]           # [B, H, chunk, D]
            k_ctx   = k[:, :, ctx_start:end]       # [B, H, ctx,   D]
            v_ctx   = v[:, :, ctx_start:end]

            chunk_len = end - start
            ctx_len   = end - ctx_start

            q_pos = torch.arange(start,     end, device=q.device)
            k_pos = torch.arange(ctx_start, end, device=q.device)

            # causal: can't attend to future positions
            causal_mask = q_pos[:, None] < k_pos[None, :]
            # window:  can't attend more than W-1 steps into the past
            window_mask = (q_pos[:, None] - k_pos[None, :]) >= W

            bias = torch.zeros(chunk_len, ctx_len, device=q.device, dtype=q.dtype)
            bias.masked_fill_(causal_mask | window_mask, float("-inf"))
            bias = bias.unsqueeze(0).unsqueeze(0)  # [1, 1, chunk, ctx]

            if padding_mask is not None:
                pad = padding_mask[:, ctx_start:end].bool()  # [B, ctx]
                pad_bias = torch.zeros(B, 1, 1, ctx_len, device=q.device, dtype=q.dtype)
                pad_bias.masked_fill_(~pad.unsqueeze(1).unsqueeze(2), float("-inf"))
                bias = bias + pad_bias

            scale = q_chunk.shape[-1] ** -0.5
            scores = torch.matmul(q_chunk, k_ctx.transpose(-2, -1)) * scale
            scores.masked_fill_(bias == float("-inf"), float("-inf"))
            scores = torch.softmax(scores, dim=-1).nan_to_num(0.0)
            out[:, :, start:end] = torch.matmul(scores, v_ctx)

        return out

    def forward(self, x, time_series, padding_mask=None):
        B, L, _ = x.shape

        h   = self.ln1(x)
        qkv = self.qkv(h).view(B, L, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if self.use_rope:
            q, k = self.rope(q, k, time_series.unsqueeze(1))

        if self.window_size is not None:
            attn_out = self._windowed_attn(q, k, v, padding_mask)
        else:
            attn_out = self._full_attn(q, k, v, padding_mask)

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

    def __init__(self, num_codes, token_dim, n_heads, n_layers, window_size=None,
                 full_attn_every_n: int = 0):
        super().__init__()

        triplet_cfg  = TripletCfg(token_dim=token_dim, vocab_size=num_codes)
        self.encoder = TripletEncoder(triplet_cfg)
        del self.encoder.cls_token

        self.blocks = nn.ModuleList([
            CausalTSBlock(token_dim, n_heads,
                          window_size=_layer_window(i, n_layers, window_size, full_attn_every_n))
            for i in range(n_layers)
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
    Causal TS encoder with a 3-class (low / normal / high) classification head.
    Output: (B, n_classes) logits. Loss: cross-entropy.
    """

    def __init__(self, num_codes, token_dim, n_heads, n_layers, n_classes=3,
                 window_size=None, use_rope=True, full_attn_every_n: int = 0,
                 rope_base: float = 10000.0, rope_index: bool = False):
        super().__init__()

        triplet_cfg  = TripletCfg(token_dim=token_dim, vocab_size=num_codes)
        self.encoder = TripletEncoder(triplet_cfg)
        del self.encoder.cls_token  # cls never used here (add_cls=False always)

        self.blocks = nn.ModuleList([
            CausalTSBlock(token_dim, n_heads,
                          window_size=_layer_window(i, n_layers, window_size, full_attn_every_n),
                          use_rope=use_rope, rope_base=rope_base)
            for i in range(n_layers)
        ])
        self.rope_index = rope_index
        self.ln_f = nn.LayerNorm(token_dim)

        self.head = nn.Sequential(
            nn.Linear(token_dim, token_dim // 2),
            nn.GELU(),
            nn.Linear(token_dim // 2, n_classes),
        )

    def forward(self, code, numeric_value, time_delta_days, numeric_value_mask,
                static_mask, time_values, ts_attn_mask, query_idx, target_code=None):
        batch = {
            "code": code, "numeric_value": numeric_value,
            "time_delta_days": time_delta_days,
            "numeric_value_mask": numeric_value_mask,
            "static_mask": static_mask,
        }
        x = self.encoder.get_embedding(batch, add_cls=False)

        if self.rope_index:
            B, L = x.shape[:2]
            time_values = torch.arange(L, device=x.device, dtype=x.dtype).unsqueeze(0).expand(B, -1)
        else:
            time_values = time_values.clamp(min=0.0)

        for blk in self.blocks:
            x = blk(x, time_series=time_values, padding_mask=ts_attn_mask)

        x = self.ln_f(x)

        B = x.size(0)
        query_out = x[torch.arange(B, device=x.device), query_idx]

        return self.head(query_out)  # (B, n_classes)
