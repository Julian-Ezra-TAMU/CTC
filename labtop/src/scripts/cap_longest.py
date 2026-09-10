"""
Select the longest-first 6.1M examples from the existing maxlen2048 datasets.
Reads from ts_{split}_dataset_full_maxlen2048, writes to ts_{split}_dataset_full_trunc2048_cap6M.
"""

import os
DATA_ROOT = os.environ.get("DATA_ROOT", "./data")
from datasets import load_from_disk

BASE = f"{DATA_ROOT}/mimic/updated"
CAP  = 6_100_000

for split, cap in [("train", CAP), ("val", 0), ("test", 0)]:
    src = f"{BASE}/ts_{split}_dataset_full_maxlen2048"
    dst = f"{BASE}/ts_{split}_dataset_full_trunc2048_cap6M"

    print(f"\n[{split}] Loading from {src} ...")
    ds = load_from_disk(src)
    print(f"[{split}] {len(ds):,} examples loaded")

    if cap > 0 and len(ds) > cap:
        print(f"[{split}] Measuring sequence lengths (32 procs) ...")
        lengths_ds = ds.map(
            lambda x: {"_len": len(x["codes"])},
            num_proc=32,
            desc=f"{split} lengths",
        )
        import numpy as np
        lens = np.array(lengths_ds["_len"])
        print(f"[{split}] Selecting top {cap:,} longest via argpartition (O(n)) ...")
        top_k = np.argpartition(lens, -cap)[-cap:]
        # sort the selected indices by length descending so the dataset is ordered
        top_k = top_k[np.argsort(lens[top_k])[::-1]]
        ds = ds.select(top_k.tolist())
        print(f"[{split}] {len(ds):,} examples after cap={cap:,}")

    print(f"[{split}] Saving to {dst} ...")
    ds.save_to_disk(dst)
    print(f"[{split}] Done.")

print("\nAll splits complete.")
