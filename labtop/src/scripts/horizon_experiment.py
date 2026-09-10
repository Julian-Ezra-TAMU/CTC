"""
horizon_experiment.py

Forecast-horizon experiment for the 2048-context TSClassifierModel.

For each lab in the vocabulary we pick N unique patients (unique ICU stays) from
the test set whose target lab is that lab. We keep the patient's context
untouched and rewrite ONLY the query triplet appended at the end
(code=target_lab, value=masked, time=T), sweeping T over
    t_last_context_event + d days,  d = 1 .. 30
so the model is asked: "what will this lab be d days from the last thing you saw?"

NOTE on time encoding (see make_hf_datasets.py:24-27): context times are
log1p(delta-minutes since the PREVIOUS event), while the target/query time is
raw minutes since the FIRST TS event (cumulative). The model was trained with
that mix, so we keep it and place the query token at
    t_new = log1p(elapsed + d * 1440),   elapsed = sum(expm1(context deltas))
i.e. d days after the patient's last observed event.

Outputs:
  <out>/horizon_predictions.parquet   one row per (lab, patient, horizon day)
  <out>/horizon_summary.csv           per-lab / per-day mean class probabilities
  <out>/horizon_curves.pdf            per-lab probability-vs-horizon plots

Usage:
  python scripts/horizon_experiment.py --data mimic
  python scripts/horizon_experiment.py --data mimic --n-patients 5 --max-days 30
"""

import os
DATA_ROOT = os.environ.get("DATA_ROOT", "./data")
OUTPUT_ROOT = os.environ.get("OUTPUT_ROOT", "./output")
import sys, os, json, math, glob, argparse
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from datasets import load_from_disk
from tqdm import tqdm

from core.models.ts_model import TSClassifierModel
from core.data.ts_collate import TSCollator

CLASS_NAMES = ["low", "normal", "high"]
MIN_PER_DAY = 1440.0

# ── CLI ───────────────────────────────────────────────────────────────────────
p = argparse.ArgumentParser()
p.add_argument("--data",        choices=["mimic", "eicu"], default="mimic")
p.add_argument("--ckpt",        default="", help="best_model.pt (auto-detected if empty)")
p.add_argument("--n-patients",  type=int, default=1, help="unique ICU stays per lab")
p.add_argument("--max-days",    type=int, default=30)
p.add_argument("--batch-size",  type=int, default=64)
p.add_argument("--labs",        default="", help="comma-separated lab names (default: all labs)")
p.add_argument("--distinct-across-labs", action="store_true",
               help="never reuse the same ICU stay for two different labs")
p.add_argument("--out",         default="")
p.add_argument("--seed",        type=int, default=0)
p.add_argument("--gpu",         type=int, default=0)
args = p.parse_args()

DEVICE = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"

_DIRS = {"mimic": f"{DATA_ROOT}/mimic/updated",
         "eicu":  f"{DATA_ROOT}/eicu/updated"}
DIR        = _DIRS[args.data]
TEST_DATA  = f"{DIR}/ts_test_dataset_full_maxlen2048"
STATS_PATH = f"{DIR}/event_code_stats_full.json"
CKPT_BASE  = f"{OUTPUT_ROOT}/labtop/ts_classifier/{args.data}"
OUT_DIR    = args.out or f"{OUTPUT_ROOT}/labtop/horizon_{args.data}"
os.makedirs(OUT_DIR, exist_ok=True)

# ── checkpoint ────────────────────────────────────────────────────────────────
if not args.ckpt:
    cands = sorted(glob.glob(f"{CKPT_BASE}/clf_dim256_h8_l2_*maxlen2048*/best_model.pt"))
    cands = [c for c in cands if "nopos" not in c and "ropeindex" not in c and "ropebase" not in c]
    if not cands:
        raise FileNotFoundError(f"No maxlen2048 checkpoint under {CKPT_BASE}")
    best, best_acc = None, -1.0
    for c in cands:
        acc = torch.load(c, map_location="cpu").get("val_acc", 0.0) or 0.0
        if acc > best_acc:
            best, best_acc = c, acc
    args.ckpt = best
    print(f"[auto] checkpoint: {args.ckpt}  (val_acc={best_acc:.4f})")

# ── stats ─────────────────────────────────────────────────────────────────────
with open(STATS_PATH) as f:
    stats = json.load(f)
code_info = {s["code_id"]: s for s in stats}
num_codes = len(stats)
LAB_TYPES = {"labevents", "lab"}
lab_ids = {s["code_id"] for s in stats
           if s.get("event_type") in LAB_TYPES and s.get("mean") is not None}
if args.labs:
    wanted = {n.strip().lower() for n in args.labs.split(",")}
    lab_ids = {cid for cid in lab_ids
               if code_info[cid].get("code_name", "").lower() in wanted}
print(f"[labs] {len(lab_ids)} target labs")

# ── model ─────────────────────────────────────────────────────────────────────
ckpt = torch.load(args.ckpt, map_location="cpu")
cfg  = ckpt.get("cfg", {})
model = TSClassifierModel(
    num_codes=num_codes,
    token_dim=cfg.get("token_dim", 256),
    n_heads=cfg.get("n_heads", 8),
    n_layers=cfg.get("n_layers", 2),
    n_classes=cfg.get("n_classes", 3),
    window_size=cfg.get("window_size", None),
    full_attn_every_n=cfg.get("full_attn_every_n", 0) or 0,
    use_rope=cfg.get("use_rope", True) and not cfg.get("no_pos", False),
    rope_base=cfg.get("rope_base", 10000.0) or 10000.0,
    rope_index=cfg.get("rope_index", False),
).to(DEVICE)
state = ckpt["model"]
if any(k.startswith("_orig_mod.") for k in state):
    state = {k.replace("_orig_mod.", ""): v for k, v in state.items()}
model.load_state_dict(state, strict=True)
model.eval()
print(f"[model] {sum(p.numel() for p in model.parameters()):,} params  "
      f"epoch={ckpt.get('epoch')}  val_acc={ckpt.get('val_acc', 0):.4f}")

collator = TSCollator(stats_path=STATS_PATH, max_seq_len=0)

# ── data ──────────────────────────────────────────────────────────────────────
print(f"[data] loading {TEST_DATA} …")
test_ds = load_from_disk(TEST_DATA)
print(f"[data] {len(test_ds):,} examples")

tgt_codes = np.asarray(test_ds["target_code"])
icu_ids   = test_ds["icu_id"] if "icu_id" in test_ds.column_names else None

rng = np.random.default_rng(args.seed)
selected = []           # (lab_id, icu_id, dataset_index)
used_stays_global = set()
for cid in sorted(lab_ids):
    idxs = np.flatnonzero(tgt_codes == cid)
    if idxs.size == 0:
        continue
    rng.shuffle(idxs)
    seen = set()
    for i in idxs:
        stay = icu_ids[int(i)] if icu_ids is not None else int(i)
        if stay in seen:
            continue
        if args.distinct_across_labs and stay in used_stays_global:
            continue
        seen.add(stay)
        used_stays_global.add(stay)
        selected.append((int(cid), stay, int(i)))
        if len(seen) >= args.n_patients:
            break
print(f"[select] {len(selected)} (lab, patient) pairs "
      f"covering {len({s[0] for s in selected})} labs")

# ── build horizon variants ────────────────────────────────────────────────────
def last_ctx_time_minutes(times, qi):
    """Cumulative raw minutes elapsed at the last context event.

    Context times are per-event log1p deltas, so elapsed time since the first TS
    event is the sum of expm1 over the non-static entries -- matching the
    cumulative scale the query token was trained on.
    """
    return float(sum(math.expm1(t) for t in times[:qi] if t >= 0.0))

jobs, meta = [], []
for lab_id, stay, ds_idx in selected:
    ex = dict(test_ds[ds_idx])
    qi = int(ex["query_idx"])
    times = list(ex["times"])
    t_last = last_ctx_time_minutes(times, qi)
    t_orig = float(math.expm1(times[qi]))
    true_cls = int(collator([ex])["target_class"][0])
    lab_name = code_info[lab_id].get("code_name", str(lab_id))

    for d in range(0, args.max_days + 1):
        new_ex = {k: (list(v) if isinstance(v, list) else v) for k, v in ex.items()}
        if d == 0:
            variant, t_new = "original", t_orig
        else:
            variant, t_new = f"day{d}", t_last + d * MIN_PER_DAY
        nt = list(new_ex["times"])
        nt[qi] = math.log1p(t_new)
        new_ex["times"] = nt
        jobs.append(new_ex)
        meta.append({
            "lab_id": lab_id, "lab_name": lab_name, "icu_id": stay,
            "ds_index": ds_idx, "variant": variant,
            "horizon_days": (np.nan if d == 0 else d),
            "true_class": true_cls,
            "target_value": float(ex["target_value"]),
            "seq_len": len(ex["codes"]),
            "t_last_ctx_min": t_last,
            "t_query_min": t_new,
            "orig_horizon_days": (t_orig - t_last) / MIN_PER_DAY,
        })
print(f"[jobs] {len(jobs):,} forward passes")

# ── inference ─────────────────────────────────────────────────────────────────
rows = []
with torch.no_grad():
    for start in tqdm(range(0, len(jobs), args.batch_size), desc="horizon sweep"):
        chunk = jobs[start:start + args.batch_size]
        b = collator(chunk)
        b = {k: (v.to(DEVICE) if isinstance(v, torch.Tensor) else v) for k, v in b.items()}
        logits = model(
            code=b["code"], numeric_value=b["numeric_value"],
            time_delta_days=b["time_delta_days"],
            numeric_value_mask=b["numeric_value_mask"],
            static_mask=b["static_mask"], time_values=b["time_delta_days"],
            ts_attn_mask=b["ts_attn_mask"], query_idx=b["query_idx"],
            target_code=b["target_code"],
        )
        probs = F.softmax(logits, dim=-1).float().cpu().numpy()
        for j, pr in enumerate(probs):
            m = dict(meta[start + j])
            m.update(p_low=float(pr[0]), p_normal=float(pr[1]), p_high=float(pr[2]),
                     pred_class=int(pr.argmax()))
            rows.append(m)

df = pd.DataFrame(rows)
df["pred_name"] = df["pred_class"].map(dict(enumerate(CLASS_NAMES)))
df["true_name"] = df["true_class"].map(dict(enumerate(CLASS_NAMES)))
pq = f"{OUT_DIR}/horizon_predictions.parquet"
df.to_parquet(pq, index=False)
print(f"\nSaved {len(df):,} rows → {pq}")

# ── summary ───────────────────────────────────────────────────────────────────
sweep = df[df.variant != "original"].copy()
summary = (sweep.groupby(["lab_name", "horizon_days"])
                .agg(n=("p_low", "size"),
                     p_low=("p_low", "mean"),
                     p_normal=("p_normal", "mean"),
                     p_high=("p_high", "mean"),
                     frac_pred_normal=("pred_class", lambda s: (s == 1).mean()),
                     agree_with_day1=("pred_class", "mean"))
                .reset_index())
csv = f"{OUT_DIR}/horizon_summary.csv"
summary.to_csv(csv, index=False)
print(f"Saved per-lab/day summary → {csv}")

# how much does the prediction drift across the 30-day horizon?
drift = (sweep.groupby(["lab_name", "icu_id"])
              .agg(n_distinct_pred=("pred_class", "nunique"),
                   p_normal_range=("p_normal", lambda s: s.max() - s.min()),
                   p_low_range=("p_low", lambda s: s.max() - s.min()),
                   p_high_range=("p_high", lambda s: s.max() - s.min()))
              .reset_index())
drift.to_csv(f"{OUT_DIR}/horizon_drift.csv", index=False)
print(f"\n[drift] labs whose prediction changes across days 1-30: "
      f"{(drift.n_distinct_pred > 1).sum()}/{len(drift)}")
print(f"[drift] mean p(normal) range over horizon: {drift.p_normal_range.mean():.4f}  "
      f"max: {drift.p_normal_range.max():.4f}")
print(drift.sort_values("p_normal_range", ascending=False).head(10).to_string(index=False))

# ── plots ─────────────────────────────────────────────────────────────────────
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

labs_sorted = sorted(summary.lab_name.unique())
pdf_path = f"{OUT_DIR}/horizon_curves.pdf"
PER_PAGE = 12
with PdfPages(pdf_path) as pdf:
    for page_start in range(0, len(labs_sorted), PER_PAGE):
        page_labs = labs_sorted[page_start:page_start + PER_PAGE]
        fig, axes = plt.subplots(3, 4, figsize=(16, 10), sharex=True)
        for ax, lab in zip(axes.ravel(), page_labs):
            s = summary[summary.lab_name == lab].sort_values("horizon_days")
            ax.plot(s.horizon_days, s.p_low,    label="low",    color="#3b82f6")
            ax.plot(s.horizon_days, s.p_normal, label="normal", color="#10b981")
            ax.plot(s.horizon_days, s.p_high,   label="high",   color="#ef4444")
            ax.set_title(lab[:32], fontsize=9)
            ax.set_ylim(0, 1)
            ax.grid(alpha=0.3)
        for ax in axes.ravel()[len(page_labs):]:
            ax.axis("off")
        for ax in axes[-1]:
            ax.set_xlabel("horizon (days ahead)")
        for ax in axes[:, 0]:
            ax.set_ylabel("mean p(class)")
        axes.ravel()[0].legend(fontsize=8)
        fig.suptitle(f"{args.data.upper()} — predicted class probability vs forecast horizon "
                     f"(n={args.n_patients} patient(s)/lab)", fontsize=12)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
print(f"Saved plots → {pdf_path}")
