"""
dump_context.py — print the raw input triplet sequence (code, value, time-delta)
for the patients selected by horizon_experiment.py, BEFORE the horizon query
triplet is appended.

Each row is one event as the model sees it:
  i      position in the sequence
  code   code_id and code_name
  z      z-scored value as stored (the model's numeric_value)
  raw    de-z-scored value (z * std + mean), i.e. the clinical value
  dt_min log1p-decoded delta minutes since the PREVIOUS event (-1 = static)
  t_cum  cumulative minutes since the first TS event

The last row (query_idx) is the query triplet: value is masked to 0 and its time
is on the cumulative scale, not a delta -- see make_hf_datasets.py:24-27.
"""

import os
DATA_ROOT = os.environ.get("DATA_ROOT", "./data")
OUTPUT_ROOT = os.environ.get("OUTPUT_ROOT", "./output")
import argparse, json, math, os
import numpy as np, pandas as pd
from datasets import load_from_disk

ap = argparse.ArgumentParser()
ap.add_argument("--dir",  default=f"{OUTPUT_ROOT}/labtop/horizon_mimic")
ap.add_argument("--data", default=f"{DATA_ROOT}/mimic/updated")
ap.add_argument("--lab",  default="", help="lab name; empty = all selected patients")
ap.add_argument("--max-events", type=int, default=0, help="0 = print all")
ap.add_argument("--out",  default="", help="also write full dump to this text file")
ap.add_argument("--context-only", action="store_true",
                help="omit the trailing query triplet: print only the context events")
args = ap.parse_args()

stats = json.load(open(f"{args.data}/event_code_stats_full.json"))
info  = {s["code_id"]: s for s in stats}

sel = (pd.read_parquet(f"{args.dir}/horizon_predictions.parquet")
         .query("variant == 'original'")[["lab_name", "icu_id", "ds_index",
                                          "true_name", "target_value"]])
if args.lab:
    sel = sel[sel.lab_name.str.lower() == args.lab.lower()]
    if sel.empty:
        raise SystemExit(f"no selected patient for lab {args.lab!r}")

ds = load_from_disk(f"{args.data}/ts_test_dataset_full_maxlen2048")
out_lines = []

def emit(s=""):
    print(s)
    out_lines.append(s)

for _, r in sel.iterrows():
    ex = ds[int(r.ds_index)]
    codes, vals, times = ex["codes"], ex["values"], ex["times"]
    qi = int(ex["query_idx"])

    emit("=" * 100)
    emit(f"TARGET LAB: {r.lab_name}   icu_id={r.icu_id}   ds_index={int(r.ds_index)}")
    emit(f"context events: {qi}   (+1 query triplet at position {qi})   "
         f"true target value={r.target_value:.3f} ({r.true_name})")
    emit("=" * 100)
    emit(f"{'i':>5} {'code':>5}  {'code_name':<34}{'z':>9}{'raw':>12}{'dt_min':>10}{'t_cum':>11}")
    emit("-" * 100)

    t_cum = 0.0
    n = qi if args.context_only else qi + 1
    rows = range(n) if not args.max_events else list(range(min(args.max_events, n)))
    for i in range(n):
        c = int(codes[i]); z = float(vals[i]); t = float(times[i])
        ci = info.get(c, {})
        mu, sd = ci.get("mean"), ci.get("std")
        raw = (z * (sd or 1.0) + (mu or 0.0)) if mu is not None else float("nan")
        if i == qi:
            dt_s, t_cum_s = "-", f"{math.expm1(t):.1f}"     # query time is cumulative
        elif t < 0:
            dt_s, t_cum_s = "static", "-"                    # static/demographic token
        else:
            dt = math.expm1(t); t_cum += dt
            dt_s, t_cum_s = f"{dt:.1f}", f"{t_cum:.1f}"
        if args.max_events and i not in rows and i != qi:
            continue
        if args.max_events and i == qi and n > args.max_events:
            emit(f"{'...':>5}  ({n - args.max_events} events omitted)")
        mark = "  <-- QUERY (value masked)" if i == qi else ""
        raw_s = "-" if raw != raw else f"{raw:.3f}"
        emit(f"{i:>5} {c:>5}  {ci.get('code_name','?')[:33]:<34}{z:>9.3f}{raw_s:>12}"
             f"{dt_s:>10}{t_cum_s:>11}{mark}")
    emit()

if args.out:
    open(args.out, "w").write("\n".join(out_lines))
    print(f"[written] {args.out}  ({len(out_lines)} lines)")
