"""
Rename existing train/valid HF datasets, then re-run preprocess.py so they
are rebuilt with the outlier_bounds.json filtering already in ehr_processor.py.
The HDF5 files are NOT touched (preprocess.py skips them if they exist).

Run from labtop/src/:
    conda run -n labtop python scripts/rebuild_datasets_with_outlier_filter.py
"""

import os
DATA_ROOT = os.environ.get("DATA_ROOT", "./data")

import shutil
import subprocess
import sys
from pathlib import Path

MAX_SEQ_LEN = 4096

DATASETS = [
    {
        "data":        "eicu",
        "data_name":   "eicu",
        "dest_path":   f"{DATA_ROOT}/eicu/",
        "data_path":   f"{DATA_ROOT}/eicu/",
        "dir_suffix":  "eicu_lab_medication_infusionDrug_treatment_intakeOutput_microLab_numeric_datetime",
    },
    {
        "data":        "mimiciv",
        "data_name":   "mimiciv",
        "dest_path":   f"{DATA_ROOT}/mimic/3.1/",
        "data_path":   f"{DATA_ROOT}/mimic/3.1/",
        "dir_suffix":  "mimiciv_labevents_emar_inputevents_procedureevents_microbiologyevents_outputevents_numeric_datetime",
    },
    {
        "data":        "hirid",
        "data_name":   "hirid",
        "dest_path":   f"{DATA_ROOT}/hirid/",
        "data_path":   os.environ.get("HIRID_RAW_PATH", f"{DATA_ROOT}/raw/hirid"),
        "dir_suffix":  "hirid_observation_tables_pharma_records_numeric_datetime",
    },
]


def backup_split(base: Path, split: str):
    src = base / f"{split}_dataset_{MAX_SEQ_LEN}"
    if not src.exists():
        print(f"  [skip] {src} does not exist")
        return
    dst = base / f"{split}_dataset_{MAX_SEQ_LEN}_pre_outlier_filter"
    if dst.exists():
        print(f"  [remove old backup] {dst}")
        shutil.rmtree(dst)
    print(f"  [backup] {src.name} → {dst.name}")
    shutil.move(str(src), str(dst))


for ds in DATASETS:
    print(f"\n{'='*60}")
    print(f"  {ds['data_name'].upper()}")
    print(f"{'='*60}")

    base = Path(ds["dest_path"]) / ds["dir_suffix"]

    # Verify prerequisites
    h5   = base / f"{ds['data_name']}.h5"
    bounds = base / "outlier_bounds.json"
    if not h5.exists():
        print(f"  ERROR: HDF5 not found at {h5} — skipping")
        continue
    if not bounds.exists():
        print(f"  WARNING: outlier_bounds.json missing — no filtering will be applied")
    else:
        print(f"  outlier_bounds.json found")

    # Back up existing splits
    for split in ("train", "valid"):
        backup_split(base, split)

    # Run preprocess.py via hydra
    cmd = [
        sys.executable, "scripts/preprocess.py",
        f"data={ds['data']}",
        f"data_name={ds['data_name']}",
        f"data_path={ds['data_path']}",
        f"dest_path={ds['dest_path']}",
        f"max_seq_len={MAX_SEQ_LEN}",
    ]
    print(f"  Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=Path(__file__).parent.parent)
    if result.returncode != 0:
        print(f"  ERROR: preprocess.py failed for {ds['data_name']}")
        sys.exit(result.returncode)
    print(f"  Done: {ds['data_name']}")

print("\nAll datasets rebuilt with outlier filtering.")
