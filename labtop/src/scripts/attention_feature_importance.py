"""
Extract first-layer attention weights from TSClassifierModel (seed 0).
For each target lab, reports the top input codes attended to by the query position.

Usage:
    python scripts/attention_feature_importance.py --ds mimic
    python scripts/attention_feature_importance.py --ds eicu
"""

import os
DATA_ROOT = os.environ.get("DATA_ROOT", "./data")
OUTPUT_ROOT = os.environ.get("OUTPUT_ROOT", "./output")
import sys, os, json, glob, argparse
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import torch
from collections import defaultdict
from datasets import load_from_disk
from torch.utils.data import DataLoader

from core.models.ts_model import TSClassifierModel, CausalTSBlock
from core.data.ts_collate import TSCollator

parser = argparse.ArgumentParser()
parser.add_argument("--ds", choices=["mimic", "eicu"], required=True)
parser.add_argument("--topk", type=int, default=5)
parser.add_argument("--max-batches", type=int, default=0, help="0 = all")
args = parser.parse_args()

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH  = 256
SEED   = 0

CONFIGS = {
    "mimic": {
        "data":      f"{DATA_ROOT}/mimic/updated/ts_test_dataset_full_maxlen610",
        "stats":     f"{DATA_ROOT}/mimic/updated/event_code_stats_full.json",
        "ckpt_glob": f"{OUTPUT_ROOT}/labtop/ts_classifier/mimic/clf_dim256_h2_l2_lr0.0003_bs256_rope_seed0_maxlen610_*/best_model.pt",
    },
    "eicu": {
        "data":      f"{DATA_ROOT}/eicu/updated/ts_test_dataset_full_maxlen610",
        "stats":     f"{DATA_ROOT}/eicu/updated/event_code_stats_full.json",
        "ckpt_glob": f"{OUTPUT_ROOT}/labtop/ts_classifier/eicu/clf_dim256_h2_l2_lr0.0003_bs256_rope_seed0_maxlen610_*/best_model.pt",
    },
}

SAVE = f"{OUTPUT_ROOT}/labtop/attn_importance_{args.ds}_s0.json"

# ── load model ────────────────────────────────────────────────────────────────
cfg = CONFIGS[args.ds]
with open(cfg["stats"]) as f:
    stats = json.load(f)
num_codes       = len(stats)
code_id_to_name = {s["code_id"]: s["code_name"] for s in stats}

ckpt_path = sorted(glob.glob(cfg["ckpt_glob"]))[0]
ckpt = torch.load(ckpt_path, map_location="cpu")
c    = ckpt["cfg"]
model = TSClassifierModel(
    num_codes=num_codes, token_dim=c["token_dim"], n_heads=c["n_heads"],
    n_layers=c["n_layers"], n_classes=c["n_classes"],
    use_rope=c.get("use_rope", True),
    window_size=c.get("window_size", None),
    full_attn_every_n=c.get("full_attn_every_n", 0),
).to(DEVICE)
model.load_state_dict(ckpt["model"])
model.eval()
print(f"Loaded: {ckpt_path}")

# ── hook first block to capture attention weights ─────────────────────────────
_attn_weights = {}   # filled each forward pass: {"attn": (B, H, L, L)}

_orig_full_attn = CausalTSBlock._full_attn

def _hooked_full_attn(self, q, k, v, padding_mask):
    B, H, L, D = q.shape
    scale = D ** -0.5
    attn = torch.matmul(q, k.transpose(-2, -1)) * scale
    causal = torch.triu(torch.ones(L, L, device=q.device, dtype=torch.bool), diagonal=1)
    attn.masked_fill_(causal.unsqueeze(0).unsqueeze(0), float("-inf"))
    if padding_mask is not None:
        attn.masked_fill_(~padding_mask.bool().unsqueeze(1).unsqueeze(2), float("-inf"))
    attn = torch.softmax(attn, dim=-1)
    if self._capture:
        _attn_weights["attn"] = attn.detach().cpu()
    return torch.matmul(attn, v)

# only patch block 0
model.blocks[0]._capture = True
model.blocks[0]._full_attn = _hooked_full_attn.__get__(model.blocks[0], CausalTSBlock)
for blk in model.blocks[1:]:
    blk._capture = False
    blk._full_attn = _hooked_full_attn.__get__(blk, CausalTSBlock)

# ── run inference ─────────────────────────────────────────────────────────────
collator = TSCollator(stats_path=cfg["stats"], max_seq_len=0)
test_ds  = load_from_disk(cfg["data"])
loader   = DataLoader(test_ds, batch_size=BATCH, shuffle=False,
                      num_workers=4, collate_fn=list)

# per target-lab: accumulate (attended_code → total_weight)
lab_code_weights = defaultdict(lambda: defaultdict(float))
lab_counts       = defaultdict(int)

with torch.no_grad():
    for batch_idx, batch_list in enumerate(loader):
        if args.max_batches > 0 and batch_idx >= args.max_batches:
            break

        batch = collator(batch_list)
        batch = {k: v.to(DEVICE) if isinstance(v, torch.Tensor) else v
                 for k, v in batch.items()}

        _ = model(
            code=batch["code"], numeric_value=batch["numeric_value"],
            time_delta_days=batch["time_delta_days"],
            numeric_value_mask=batch["numeric_value_mask"],
            static_mask=batch["static_mask"],
            time_values=batch["time_delta_days"],
            ts_attn_mask=batch["ts_attn_mask"],
            query_idx=batch["query_idx"],
        )

        # attn: (B, H, L, L) on CPU
        attn      = _attn_weights["attn"]           # (B, H, L, L)
        attn_mean = attn.mean(dim=1)                # (B, L, L) — avg over heads
        codes_cpu = batch["code"].cpu()             # (B, L)
        query_idx = batch["query_idx"].cpu()        # (B,)
        tgt_codes = batch["target_code"].cpu()      # (B,)

        B = attn_mean.size(0)
        for i in range(B):
            qi      = int(query_idx[i])
            tgt_cid = int(tgt_codes[i])
            tgt_lab = code_id_to_name.get(tgt_cid, str(tgt_cid))

            # attention from query position → all context positions (before qi)
            query_attn = attn_mean[i, qi, :qi].numpy()   # (qi,)
            ctx_codes  = codes_cpu[i, :qi].numpy()       # (qi,)

            if len(query_attn) == 0:
                continue

            # accumulate attention weight per context code
            for pos, (w, cid) in enumerate(zip(query_attn, ctx_codes)):
                cname = code_id_to_name.get(int(cid), str(cid))
                lab_code_weights[tgt_lab][cname] += float(w)

            lab_counts[tgt_lab] += 1

        if (batch_idx + 1) % 20 == 0:
            print(f"  {(batch_idx+1)*BATCH:,}/{len(test_ds):,}", flush=True)

# ── summarise top-k per lab ───────────────────────────────────────────────────
results = {}
print(f"\n{'='*65}")
print(f"  Top-{args.topk} attended input codes per target lab  ({args.ds.upper()})")
print(f"{'='*65}")

for lab in sorted(lab_code_weights):
    weights = lab_code_weights[lab]
    n       = lab_counts[lab]
    # normalise by sample count → avg attention weight per code
    top = sorted(weights.items(), key=lambda x: -x[1] / n)[:args.topk]
    results[lab] = [{"code": name, "avg_attn": round(w / n, 6)} for name, w in top]
    top_str = ", ".join(f"{name} ({w/n:.4f})" for name, w in top)
    print(f"  {lab:<45}  n={n:>6,}  →  {top_str}")

with open(SAVE, "w") as f:
    json.dump(results, f, indent=2)
print(f"\nSaved → {SAVE}")
