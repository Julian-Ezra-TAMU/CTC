import json
import math
import re
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

from datasets import load_from_disk
from transformers import AutoTokenizer

# ---------------- CONFIG ----------------
TRAIN_DATASET_DIR = "/ssd-shared/julian_data/eicu/eicu_lab_medication_infusionDrug_treatment_intakeOutput_microLab_numeric_datetime/train_dataset_4096"
VAL_DATASET_DIR = "/ssd-shared/julian_data/eicu/eicu_lab_medication_infusionDrug_treatment_intakeOutput_microLab_numeric_datetime/valid_dataset_4096"
TOKENIZER_PATH = "/ssd-shared/julian_data/eicu/eicu_lab_medication_infusionDrug_treatment_intakeOutput_microLab_numeric_datetime/tokenizer"
OUTPUT_CODE_STATS = "/ssd-shared/julian_data/eicu/event_code_stats.json"
MAX_ROWS_TRAIN = None  # set e.g. to 10000 for debugging, or None for full
MAX_ROWS_VAL = None    # same idea for val
# ----------------------------------------


def extract_header_and_body(text: str) -> tuple[str, str]:
    """
    Split decoded text into:
      - header: static info (age, gender, race, etc.)
      - body:   everything starting from first [DAY_...
    """
    idx = text.find("[DAY_")
    if idx == -1:
        return text.strip(), ""
    header = text[:idx].strip()
    body = text[idx:].strip()
    return header, body


def decode_body_to_events(body_text: str) -> List[str]:
    """
    Split body text into event strings using '|endofevent|' as delimiter.
    """
    raw_events = body_text.split("|endofevent|")
    events = [e.strip() for e in raw_events if e.strip()]
    return events


def parse_event_text(event_text: str) -> Dict[str, Any]:
    """
    Split an event into:
      - time_tokens: ["DAY_1", "MON", "05h", "40m"]
      - rest_tokens: tokens after time, e.g. ["lab", "albumin", "1.", "6", "g", "/", "dl"]
    """
    parts = event_text.split()
    time_tokens = []
    rest_tokens = []

    for p in parts:
        if p.startswith("[") and p.endswith("]"):
            time_tokens.append(p[1:-1])  # strip brackets
        else:
            rest_tokens.append(p)

    return {
        "time_tokens": time_tokens,
        "rest_tokens": rest_tokens,
    }


# ------------- LAB PARSING ------------- #

digit_or_dot = re.compile(r"^[\d\.\-]+$")


def normalize_unit_text(unit_tokens: List[str]) -> Optional[str]:
    """
    Convert unit tokens to a clean text unit:
      ["g", "/", "dl"]     -> "g/dl"
      ["units", "/", "l"]  -> "units/l"
      ["mm", "hg"]         -> "mm hg"
      ["%"]                -> "%"
    """
    if not unit_tokens:
        return None
    raw = " ".join(unit_tokens).strip()
    if not raw:
        return None
    # remove spaces around '/'
    raw = re.sub(r"\s*/\s*", "/", raw)
    # collapse multiple spaces
    raw = re.sub(r"\s+", " ", raw)
    return raw


def parse_lab_event(rest_tokens: List[str]) -> Tuple[str, Optional[float], Optional[str]]:
    """
    Handles both:
      "lab alkaline phos. 87. 0 units / l" -> name="alkaline phos.", value=87.0, unit="units/l"
      "lab alkaline phos. units / l"       -> name="alkaline phos.", value=None, unit="units/l"
      "lab albumin 1. 6 g / dl"           -> name="albumin", value=1.6, unit="g/dl"
      "lab albumin g / dl"                -> name="albumin", value=None, unit="g/dl"
    """
    if not rest_tokens:
        return "", None, None

    event_type = rest_tokens[0].lower()
    if event_type != "lab":
        lab_name = " ".join(rest_tokens[1:]).strip()
        return lab_name, None, None

    tail = rest_tokens[1:]  # tokens after "lab"

    # 1) Try numeric-based parsing (normal case)
    first_num_idx: Optional[int] = None
    for idx, tok in enumerate(tail):
        if digit_or_dot.match(tok):
            first_num_idx = idx
            break

    if first_num_idx is not None:
        # lab_name = everything up to the first numeric token
        name_tokens = tail[:first_num_idx]
        lab_name = " ".join(name_tokens).strip()

        # numeric sequence = all consecutive numeric-ish tokens
        numeric_pieces = []
        j = first_num_idx
        while j < len(tail) and digit_or_dot.match(tail[j]):
            numeric_pieces.append(tail[j])
            j += 1

        joined = "".join(numeric_pieces)  # e.g. ["87.", "0"] -> "87.0"
        try:
            value_raw = float(joined)
        except ValueError:
            cleaned = re.sub(r"[^\d\.\-]", "", joined)
            try:
                value_raw = float(cleaned)
            except ValueError:
                value_raw = None

        # unit: everything after numeric sequence
        unit_tokens = tail[j:]
        unit = normalize_unit_text(unit_tokens)

        return lab_name, value_raw, unit

    # 2) Fallback: no numeric token at all (e.g. "lab alkaline phos. units / l")
    if not tail:
        return "", None, None

    # Try last 1–3 tokens as unit, rest as lab_name, longest unit first
    for split_back in range(min(3, len(tail)), 0, -1):
        name_tokens = tail[:-split_back]
        unit_tokens = tail[-split_back:]
        if name_tokens:
            lab_name = " ".join(name_tokens).strip()
            unit = normalize_unit_text(unit_tokens)
            if lab_name and unit:
                return lab_name, None, unit

    # If nothing worked, treat entire tail as name
    lab_name = " ".join(tail).strip()
    return lab_name, None, None


def parse_med_or_io_event(rest_tokens: List[str]) -> str:
    """
    For 'medication' or 'intakeoutput':
      code_name = everything AFTER the event_type token.

    Examples:
      ["medication", "3", "ml", "-", "ipratropium", ...]
        -> "3 ml - ipratropium ..."
      ["intakeoutput", "bodyweight", "(", "kg", ")"]
        -> "bodyweight ( kg )"
    """
    if len(rest_tokens) <= 1:
        return ""
    return " ".join(rest_tokens[1:]).strip()


def process_dataset(
    ds,
    tokenizer,
    code_stats: Dict[str, Dict[str, Any]],
    max_rows: Optional[int] = None,
    label: str = "",
):
    """
    Process one HF dataset (train or val), updating code_stats in-place.
    """
    n_rows = len(ds)
    if max_rows is not None:
        n_rows = min(n_rows, max_rows)
        ds = ds.select(range(n_rows))

    print(f"Processing {label}: {n_rows} rows")

    for i in range(n_rows):
        row = ds[i]
        token_ids = row["tokens"]
        if hasattr(token_ids, "tolist"):
            token_ids = token_ids.tolist()

        full_text = tokenizer.decode(token_ids, skip_special_tokens=False)
        header, body_text = extract_header_and_body(full_text)
        events_text = decode_body_to_events(body_text)

        for ev_text in events_text:
            parsed = parse_event_text(ev_text)
            rest_tokens = parsed["rest_tokens"]
            if not rest_tokens:
                continue

            event_type = rest_tokens[0].lower()
            code_name = ""
            numeric_value = None
            unit = None

            if event_type == "lab":
                lab_name, numeric_value, unit = parse_lab_event(rest_tokens)
                code_name = lab_name
            elif event_type in ("medication", "intakeoutput"):
                code_name = parse_med_or_io_event(rest_tokens)
            else:
                # unexpected type: everything after first token as code_name
                code_name = " ".join(rest_tokens[1:]).strip()

            code_name = code_name.lower().strip()
            if not code_name:
                continue

            if code_name not in code_stats:
                code_stats[code_name] = {
                    "event_type": event_type,
                    "count": 0,
                    "numeric_values": [],
                    "unit_counts": {} if event_type == "lab" else None,
                    "first_example_event": ev_text,
                }

            info = code_stats[code_name]
            info["count"] += 1

            if numeric_value is not None and not math.isnan(numeric_value):
                info["numeric_values"].append(numeric_value)

            if event_type == "lab" and unit is not None and info["unit_counts"] is not None:
                uc = info["unit_counts"]
                uc[unit] = uc.get(unit, 0) + 1

        if (i + 1) % 10000 == 0:
            print(f"  {label}: processed {i+1}/{n_rows} rows... codes so far: {len(code_stats)}")


def main():
    print(f"Loading tokenizer from {TOKENIZER_PATH} ...")
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH)

    print(f"Loading train dataset from {TRAIN_DATASET_DIR} ...")
    train_ds = load_from_disk(TRAIN_DATASET_DIR)

    print(f"Loading val dataset from {VAL_DATASET_DIR} ...")
    val_ds = load_from_disk(VAL_DATASET_DIR)

    # Global code_stats across train + val
    code_stats: Dict[str, Dict[str, Any]] = {}

    # Process train
    process_dataset(
        train_ds,
        tokenizer,
        code_stats,
        max_rows=MAX_ROWS_TRAIN,
        label="train",
    )

    # Process val
    process_dataset(
        val_ds,
        tokenizer,
        code_stats,
        max_rows=MAX_ROWS_VAL,
        label="val",
    )

    # Compute stats per code_name and assign IDs
    print("Computing statistics and assigning code IDs...")
    sorted_names = sorted(code_stats.keys())  # alphabetical; change if you want first-seen order
    final_entries = []

    for idx, name in enumerate(sorted_names):
        info = code_stats[name]
        entry = {
            "code_id": idx,
            "code_name": name,
            "event_type": info["event_type"],
            "count": info["count"],
            "first_example_event": info["first_example_event"],
        }

        values = info["numeric_values"]
        if values:
            vmin = float(min(values))
            vmax = float(max(values))
            mean = float(sum(values) / len(values))
            if len(values) > 1:
                var = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
                std = float(math.sqrt(var))
            else:
                std = 0.0
            entry["numeric_stats"] = {
                "count_numeric": len(values),
                "min": vmin,
                "max": vmax,
                "mean": mean,
                "std": std,
            }
        else:
            entry["numeric_stats"] = {
                "count_numeric": 0,
                "min": None,
                "max": None,
                "mean": None,
                "std": None,
            }

        if info["event_type"] == "lab":
            unit_counts = info["unit_counts"] or {}
            if unit_counts:
                unit_mode = max(unit_counts.items(), key=lambda x: x[1])[0]
                unique_units = list(unit_counts.keys())
            else:
                unit_mode = None
                unique_units = []
            entry["unit_mode"] = unit_mode
            entry["unique_units"] = unique_units
        else:
            entry["unit_mode"] = None
            entry["unique_units"] = []

        final_entries.append(entry)

    print(f"Found {len(final_entries)} distinct event codes.")
    Path(OUTPUT_CODE_STATS).parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_CODE_STATS, "w") as f:
        json.dump(final_entries, f, indent=2)
    print(f"Saved code statistics to {OUTPUT_CODE_STATS}")


if __name__ == "__main__":
    main()