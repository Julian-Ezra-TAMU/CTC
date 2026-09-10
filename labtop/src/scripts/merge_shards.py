"""
Merge results_shard*.json files into a single results.json.
Run this after all shard jobs have completed.

Usage:
    python scripts/merge_shards.py --dir {DATA_ROOT}/mimic/3.1/mimiciv_...
    python scripts/merge_shards.py --dir {DATA_ROOT}/eicu/eicu_... --num_shards 8
"""

DATA_ROOT = os.environ.get("DATA_ROOT", "./data")
import json
import glob
import os
import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=str, required=True,
                        help="Directory containing results_shard*.json files (same as data_path)")
    parser.add_argument("--num_shards", type=int, default=None,
                        help="Expected number of shards (warns if any are missing)")
    args = parser.parse_args()

    SHARD_DIR = args.dir
    OUTPUT    = os.path.join(args.dir, "results.json")

    shard_files = sorted(glob.glob(os.path.join(SHARD_DIR, "results_shard*.json")))

    if not shard_files:
        print("No shard files found — nothing to merge.")
        return

    if args.num_shards and len(shard_files) != args.num_shards:
        print(f"WARNING: expected {args.num_shards} shards but found {len(shard_files)}:")
        for f in shard_files:
            print(f"  {f}")
        resp = input("Continue anyway? [y/N]: ")
        if resp.strip().lower() != "y":
            return

    all_results = []
    for path in shard_files:
        with open(path) as f:
            data = json.load(f)
        print(f"  {os.path.basename(path)}: {len(data):,} examples")
        all_results.extend(data)

    with open(OUTPUT, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\nMerged {len(all_results):,} total examples → {OUTPUT}")


if __name__ == "__main__":
    main()
