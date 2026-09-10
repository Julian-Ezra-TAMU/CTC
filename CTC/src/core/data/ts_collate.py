import json
import torch
from torch.nn.utils.rnn import pad_sequence
from core.data.reference_ranges import lookup, lookup_eicu


class TSCollator:
    def __init__(self, stats_path, max_seq_len: int = 0):
        with open(stats_path) as f:
            stats = json.load(f)
        self.means        = {s["code_id"]: s["mean"] or 0.0 for s in stats}
        self.stds         = {s["code_id"]: max(s["std"] or 1.0, 1e-3) for s in stats}
        self.numeric_codes = {s["code_id"] for s in stats if s.get("mean") is not None}

        # Build severity thresholds: {"male": (lo,hi), "female": (lo,hi)} per code.
        # Priority: clinical reference ranges → fallback: mean ± 1 std (same for both sexes).
        matched, fallback = 0, 0
        self.thresholds = {}
        for s in stats:
            cid = s["code_id"]
            etype = s.get("event_type")
            if etype == "labevents":
                rng = lookup(s.get("code_name", ""))
            elif etype == "lab":
                rng = lookup_eicu(s.get("code_name", ""))
            else:
                rng = None
            if rng is not None:
                self.thresholds[cid] = rng
                matched += 1
            elif s.get("mean") is not None:
                m  = s["mean"]
                sd = max(s["std"] or 1.0, 1e-3)
                self.thresholds[cid] = {"male": (m - sd, m + sd), "female": (m - sd, m + sd)}
                fallback += 1
        print(f"[TSCollator] severity thresholds: {matched} clinical, {fallback} mean±std fallback")

        # Detect gender code IDs from the stats vocabulary.
        # LabTOP encodes gender as binary events named "gender M" / "gender F".
        self.sex_male_codes   = set()
        self.sex_female_codes = set()
        for s in stats:
            n = s.get("code_name", "").lower().replace("_", " ")
            if "gender" in n or "sex" in n:
                if any(tok in n.split() for tok in ("f", "female", "w", "woman")):
                    self.sex_female_codes.add(s["code_id"])
                elif any(tok in n.split() for tok in ("m", "male", "man")):
                    self.sex_male_codes.add(s["code_id"])
        print(f"[TSCollator] gender codes — male: {self.sex_male_codes}  female: {self.sex_female_codes}")
        self.max_seq_len = max_seq_len

    def _get_sex(self, codes) -> str:
        """Return 'male', 'female', or None based on gender code presence."""
        code_set = set(codes)
        if code_set & self.sex_male_codes:
            return "male"
        if code_set & self.sex_female_codes:
            return "female"
        return None

    def _severity(self, value: float, code_id: int, sex: str) -> int:
        """Map a raw lab value to 0=low, 1=normal, 2=high using sex-specific thresholds."""
        rng = self.thresholds.get(code_id)
        if rng is None:
            return 1

        if sex in rng:
            low, high = rng[sex]
        else:
            # Unknown sex: average the two ranges
            low  = (rng["male"][0] + rng["female"][0]) / 2
            high = (rng["male"][1] + rng["female"][1]) / 2

        return 0 if value < low else (2 if value > high else 1)

    def __call__(self, batch):
        if self.max_seq_len > 0:
            # keep first 3 (demographics) + most recent (max_seq_len - 3) events
            n_ctx = max(self.max_seq_len - 3, 0)
            new_batch = []
            for b in batch:
                orig_len = len(b["codes"])
                keep_start = max(3, orig_len - n_ctx) if n_ctx else orig_len  # first kept non-demo index
                new_b = {**b,
                         "codes":  b["codes"][:3] + b["codes"][3:][-n_ctx:] if n_ctx else b["codes"][:3],
                         "values": b["values"][:3] + b["values"][3:][-n_ctx:] if n_ctx else b["values"][:3],
                         "times":  b["times"][:3] + b["times"][3:][-n_ctx:] if n_ctx else b["times"][:3]}
                # remap query_idx to new sequence
                if "query_idx" in b:
                    qi = b["query_idx"]
                    if qi >= keep_start:
                        new_b["query_idx"] = 3 + (qi - keep_start)
                    else:
                        new_b["query_idx"] = min(qi, len(new_b["codes"]) - 1)
                new_batch.append(new_b)
            batch = new_batch
        codes  = [torch.tensor(b["codes"],  dtype=torch.long)    for b in batch]
        times  = [torch.tensor(b["times"],  dtype=torch.float32) for b in batch]

        if "query_idx" in batch[0]:
            query_idx = torch.tensor([b["query_idx"] for b in batch], dtype=torch.long)
        else:
            import numpy as _np
            query_idx = torch.tensor([
                int(_np.argmin(_np.abs(_np.array(b["times"], dtype=_np.float32) - b["target_time"])))
                for b in batch
            ], dtype=torch.long)
        target_code = torch.tensor([b["target_code"] for b in batch], dtype=torch.long)

        target_value_raw = torch.tensor([b["target_value"] for b in batch], dtype=torch.float32)
        target_value = torch.tensor(
            [(b["target_value"] - self.means[b["target_code"]]) / self.stds[b["target_code"]] for b in batch],
            dtype=torch.float32,
        )
        target_class = torch.tensor(
            [self._severity(b["target_value"], b["target_code"], self._get_sex(b["codes"]))
             for b in batch],
            dtype=torch.long,
        )

        values = [torch.tensor(b["values"], dtype=torch.float32) for b in batch]

        codes_pad  = pad_sequence(codes,  batch_first=True, padding_value=0)
        values_pad = pad_sequence(values, batch_first=True, padding_value=0.0)
        times_pad  = pad_sequence(times,  batch_first=True, padding_value=0.0)

        ts_attn_mask = pad_sequence(
            [torch.ones(len(c), dtype=torch.float32) for c in codes],
            batch_first=True,
            padding_value=0.0,
        )

        numeric_value_mask = pad_sequence(
            [torch.tensor([1.0 if c.item() in self.numeric_codes else 0.0 for c in seq],
                          dtype=torch.float32) for seq in codes],
            batch_first=True, padding_value=0.0,
        )
        for i, qi in enumerate(query_idx):
            numeric_value_mask[i, qi] = 0.0

        static_mask = torch.zeros_like(codes_pad, dtype=torch.bool)

        out = {
            "code":               codes_pad,
            "numeric_value":      values_pad,
            "time_delta_days":    times_pad,
            "numeric_value_mask": numeric_value_mask,
            "static_mask":        static_mask,
            "ts_attn_mask":       ts_attn_mask,
            "query_idx":          query_idx,
            "target_code":        target_code,
            "target_value":       target_value,
            "target_value_raw":   target_value_raw,
            "target_class":       target_class,      # 0=low, 1=normal, 2=high
        }
        if "icu_id" in batch[0]:
            out["icu_id"] = [b["icu_id"] for b in batch]
        return out
