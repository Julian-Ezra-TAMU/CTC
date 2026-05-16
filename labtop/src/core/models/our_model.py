import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2LMHeadModel, GPT2Config

def check_tensor(name, x):
    if torch.isnan(x).any() or torch.isinf(x).any():
        print(f"🚨 NaN in {name}")
        print("max:", x.abs().max())
        exit()
    if x.abs().max() > 100:
        print(f"⚠️ Large {name}:", x.abs().max())
# ============================================================
# TS Embeddings
# ============================================================

class CVE(nn.Module):
    def __init__(self, token_dim):
        super().__init__()
        self.layer = nn.Linear(1, token_dim)

    def forward(self, x):
        return self.layer(x.unsqueeze(-1))


class TripletCfg:
    def __init__(self, token_dim, vocab_size):
        self.token_dim = token_dim
        self.vocab_size = vocab_size


class TripletEncoder(nn.Module):
    def __init__(self, cfg: TripletCfg):
        super().__init__()
        self.token_dim = cfg.token_dim

        self.date_embedder = CVE(cfg.token_dim)
        self.code_embedder = nn.Embedding(cfg.vocab_size, cfg.token_dim)
        self.numeric_value_embedder = CVE(cfg.token_dim)

        self.cls_token = nn.Parameter(torch.zeros(1, 1, cfg.token_dim))
        nn.init.normal_(self.cls_token, std=0.01)

    def get_embedding(self, batch, add_cls=True):
        static_mask = batch["static_mask"].unsqueeze(-1)
        code = batch["code"]
        numeric_value = batch["numeric_value"]

        time_delta_days = torch.log1p(batch["time_delta_days"].float().clamp(min=0.0))
        numeric_value_mask = batch["numeric_value_mask"].unsqueeze(-1)
        

        
        time_emb = self.date_embedder(time_delta_days) * ~static_mask
        code_emb = self.code_embedder(code)
        val_emb = self.numeric_value_embedder(numeric_value) * numeric_value_mask
        embedding = time_emb + code_emb + val_emb
        #print(embedding)
        if add_cls:
            B = embedding.size(0)
            cls = self.cls_token.expand(B, 1, -1)
            embedding = torch.cat([cls, embedding], dim=1)
        #print(embedding)
        return embedding


# ============================================================
# RoPE
# ============================================================

def rotate_half(x):
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack([-x2, x1], dim=-1).reshape_as(x)


class TimeAwareRoPE(nn.Module):
    def __init__(self, dim):
        super().__init__()
        assert dim % 2 == 0

        inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, q, k, time_series):
        inv = self.inv_freq.to(q.device)

        freqs = torch.einsum("...l,d->...ld", time_series.float(), inv)
        sin, cos = freqs.sin(), freqs.cos()

        sin = torch.repeat_interleave(sin, 2, dim=-1).to(q.dtype)
        cos = torch.repeat_interleave(cos, 2, dim=-1).to(q.dtype)

        return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin


# ============================================================
# TS Transformer Block (RoPE + Window Attention)
# ============================================================

class TSBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, use_rope=True, window_size=None):
        super().__init__()
        assert embed_dim % num_heads == 0

        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.use_rope = use_rope
        self.window_size = window_size

        self.qkv = nn.Linear(embed_dim, 3 * embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

        if use_rope:
            self.rope = TimeAwareRoPE(self.head_dim)

        self.ln1 = nn.LayerNorm(embed_dim)
        self.ln2 = nn.LayerNorm(embed_dim)

        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.GELU(),
            nn.Linear(4 * embed_dim, embed_dim),
        )

    def forward(self, x, time_series, attn_mask=None):
        B, L, H = x.shape

        h = self.ln1(x)
        qkv = self.qkv(h).view(B, L, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(2)

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # =========================
        # RoPE (optional)
        # =========================
        if self.use_rope:
            q, k = self.rope(q, k, time_series.unsqueeze(1))

        attn_out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=None if attn_mask is None else (attn_mask.unsqueeze(1).unsqueeze(2) == 0) * -1e4,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, L, H)

        x = x + self.out_proj(attn_out)
        x = x + self.mlp(self.ln2(x))

        return x


# ============================================================
# TS Transformer
# ============================================================

class TimeSeriesTransformerCLS(nn.Module):
    def __init__(self, embed_dim, num_layers=2, num_heads=4,
                 use_rope=True, window_size=None):
        super().__init__()

        self.blocks = nn.ModuleList([
            TSBlock(embed_dim, num_heads, use_rope, window_size)
            for _ in range(num_layers)
        ])

        self.ln_f = nn.LayerNorm(embed_dim)

    def forward(self, x, time_series, attn_mask=None):
        for blk in self.blocks:
            x = blk(x, time_series, attn_mask)
        return self.ln_f(x)


# ============================================================
# TS Adapter
# ============================================================

class TimeSeriesAdapterCLS(nn.Module):
    def __init__(self, triplet_cfg, hidden_size,
                 use_rope=True, window_size=None):
        super().__init__()

        self.encoder = TripletEncoder(triplet_cfg)

        self.transformer = TimeSeriesTransformerCLS(
            triplet_cfg.token_dim,
            use_rope=use_rope,
            window_size=window_size
        )

        self.projector = nn.Linear(triplet_cfg.token_dim, hidden_size)

    def forward(self, batch, time_values, attn_mask=None):
        ts_embeds = self.encoder.get_embedding(batch)

        time_values = time_values.clamp(min=0.0)
        cls_time = time_values.mean(dim=1, keepdim=True)
        full_time = torch.cat([cls_time, time_values], dim=1)

        # 🔥 expand mask for CLS
        if attn_mask is not None:
            cls_mask = torch.ones(attn_mask.size(0), 1, device=attn_mask.device)
            attn_mask = torch.cat([cls_mask, attn_mask], dim=1)

        full_emb = self.transformer(ts_embeds, full_time, attn_mask)
        
        cls = full_emb[:, 0]
        
        out = self.projector(cls)
        return out


# ============================================================
# Injection
# ============================================================

def inject_ts_cls(inputs_embeds, ts_cls, ts_token_mask):
    positions = (ts_token_mask.cumsum(dim=1) == 1)
    ts_cls = ts_cls.unsqueeze(1)

    return torch.where(
        positions.unsqueeze(-1),
        ts_cls,
        inputs_embeds
    )


def inject_ts_cls_residual(inputs_embeds, ts_cls, ts_token_mask, gate):
    positions = (ts_token_mask.cumsum(dim=1) == 1).unsqueeze(-1).to(inputs_embeds.dtype)
    ts_cls = ts_cls.unsqueeze(1)

    # Start near the original token embedding behavior and let training
    # learn how much TS signal to mix in.
    return inputs_embeds + positions * (gate * ts_cls)


# ============================================================
# Full Model
# ============================================================

class LabTOP_TSModel(nn.Module):
    def __init__(self, config, tokenizer, ts_vocab_size):
        super().__init__()

        self.hidden_size = config["model"]["hidden_dim"]

        gpt_config = GPT2Config(
            n_embd=self.hidden_size,
            n_head=config["model"]["n_heads"],
            n_layer=config["model"]["n_layers"],
            n_positions=config["max_seq_len"],
            vocab_size=len(tokenizer),
        )

        try:
            self.lm = GPT2LMHeadModel(gpt_config, attn_implementation="flash_attention_2")
        except Exception:
            self.lm = GPT2LMHeadModel(gpt_config)

        ts_token = "<|ts|>"
        tokenizer.add_special_tokens({"additional_special_tokens": [ts_token]})
        self.lm.resize_token_embeddings(len(tokenizer))
        self.ts_token_id = tokenizer.convert_tokens_to_ids(ts_token)

        triplet_cfg = TripletCfg(
            token_dim=config["ts"]["hidden_dim"],
            vocab_size=ts_vocab_size
        )

        self.ts_adapter = TimeSeriesAdapterCLS(
            triplet_cfg,
            hidden_size=self.hidden_size,
            use_rope=config["ts"].get("use_rope", False),
            window_size=config["ts"].get("window_size", None),
        )
        self.ts_proj_ln = nn.LayerNorm(self.hidden_size)
        self.ts_inject_gate = nn.Parameter(torch.tensor(1.0))

    def forward(self, input_ids, attention_mask=None, labels=None,
                code=None, time_delta_days=None,
                static_mask=None, numeric_value_mask=None,
                numeric_value=None, time_values=None, ts_attn_mask=None):

        inputs_embeds = self.lm.get_input_embeddings()(input_ids)
        dtype = inputs_embeds.dtype

        ts_batch = {
            "code": code,
            "time_delta_days": time_delta_days,
            "static_mask": static_mask,
            "numeric_value_mask": numeric_value_mask,
            "numeric_value": numeric_value,
        }

        ts_cls = self.ts_adapter(ts_batch, time_values, ts_attn_mask)
        ts_cls = ts_cls.to(dtype)
        ts_cls = self.ts_proj_ln(ts_cls)

        mask = (input_ids == self.ts_token_id)
        gate = torch.tanh(self.ts_inject_gate).to(dtype)
        inputs_embeds = inject_ts_cls_residual(inputs_embeds, ts_cls, mask, gate)

        return self.lm(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            labels=labels,
        )
