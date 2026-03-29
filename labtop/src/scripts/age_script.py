import json
from pathlib import Path
from typing import List

from datasets import load_from_disk
from transformers import AutoTokenizer

DATASET_DIR = "/ssd-shared/julian_data/eicu/eicu_lab_medication_infusionDrug_treatment_intakeOutput_microLab_numeric_datetime/train_dataset_4096"
TOKENIZER_PATH = "/ssd-shared/julian_data/eicu/eicu_lab_medication_infusionDrug_treatment_intakeOutput_microLab_numeric_datetime/tokenizer"
OUTPUT_STATS = "/ssd-shared/julian_data/eicu/age_stats.json"

def extract_header(text: str) -> str:
    # Header ends where the first time token starts "[DAY_"
    idx = text.find("[DAY_")
    if idx == -1:
        return text.strip()
    return text[:idx].strip()

def parse_age_from_header(header: str) -> float | None:
    # header format: "age 57 | gender female | race asian"
    parts = header.lower().split("|")
    for part in parts:
        part = part.strip()
        if part.startswith("age"):
            # "age 57"
            tokens = part.split()
            if len(tokens) >= 2:
                try:
                    return float(tokens[1])
                except ValueError:
                    return None
    return None

def main():
    print(f"Loading dataset from {DATASET_DIR} ...")
    ds = load_from_disk(DATASET_DIR)
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH)

    ages: List[float] = []

    for i in range(len(ds)):
        row = ds[i]
        token_ids = row["tokens"]
        if hasattr(token_ids, "tolist"):
            token_ids = token_ids.tolist()

        text = tokenizer.decode(token_ids, skip_special_tokens=False)
        header = extract_header(text)
        age = parse_age_from_header(header)
        if age is not None:
            ages.append(age)

        if (i + 1) % 10000 == 0:
            print(f"Processed {i+1}/{len(ds)} rows... found {len(ages)} ages so far")

    if not ages:
        print("No ages found!")
        return

    age_min = min(ages)
    age_max = max(ages)
    stats = {"age_min": age_min, "age_max": age_max}
    print("Age stats:", stats)

    Path(OUTPUT_STATS).parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_STATS, "w") as f:
        json.dump(stats, f, indent=2)

    print(f"Saved age stats to {OUTPUT_STATS}")

if __name__ == "__main__":
    main()