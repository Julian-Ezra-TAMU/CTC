import torch
from torch.nn.utils.rnn import pad_sequence
import json


class EHRGPTCollator:
    def __init__(self, stats_path, pad_token_id):
        self.pad_token_id = pad_token_id

        # ============================================
        # LOAD STATS (once)
        # ============================================
        with open(stats_path, "r") as f:
            stats = json.load(f)

        stats = sorted(stats, key=lambda x: x["code_id"])

        self.means = torch.tensor(
            [s["mean"] if s["mean"] is not None else 0.0 for s in stats],
            dtype=torch.float32
        )

        self.stds = torch.tensor(
            [max(s["std"] if s["std"] is not None else 1.0, 1e-3) for s in stats],
            dtype=torch.float32
        )



    def __call__(self, batch):

        # ============================================================
        # TEXT (already fixed length)
        # ============================================================
        input_ids = torch.tensor([b["input_ids"] for b in batch], dtype=torch.long)
        attention_mask = torch.tensor([b["attention_mask"] for b in batch], dtype=torch.long)
        labels = torch.tensor([b["labels"] for b in batch], dtype=torch.long)

         # ============================================================
        # 🔥 MASK EOS TOKEN (DEBUG FIX)
        # ============================================================
        # assume EOS is the highest token id OR explicitly set it
        #eos_token_id = input_ids.max().item()  # quick hack (see note below)

        # better if you KNOW it:
        # eos_token_id = 29547

        # labels[labels == eos_token_id] = -100
        # ============================================================
        # TIME SERIES (variable length → pad)
        # ============================================================
        codes = [torch.tensor(b["code"], dtype=torch.long) for b in batch]

        # 🔥 RAW VALUES
        values_raw = [torch.tensor(b["numeric_value"], dtype=torch.float32) for b in batch]

        times = [torch.tensor(b["time_values"], dtype=torch.float32) for b in batch]

        # Pad sequences
        code_pad = pad_sequence(codes, batch_first=True, padding_value=0)
        value_raw_pad = pad_sequence(values_raw, batch_first=True, padding_value=0.0)
        time_pad = pad_sequence(times, batch_first=True, padding_value=0.0)

        
        # ============================================================
        # NORMALIZATION (🔥 CORE FIX)
        # ============================================================
        # means = self.means.to(code_pad.device)[code_pad]
        # stds = self.stds.to(code_pad.device)[code_pad]

        #value_pad = (value_raw_pad - means) / (stds + 1e-6)

        # ============================================================
        # ATTENTION MASK
        # ============================================================
        ts_attn_mask = pad_sequence(
            [torch.ones(len(x), dtype=torch.float32) for x in codes],
            batch_first=True,
            padding_value=0
        )

        # ============================================================
        # OTHER MASKS
        # ============================================================
        static_mask = torch.zeros_like(code_pad, dtype=torch.bool)
        numeric_value_mask = ts_attn_mask.clone()
        
        # ============================================================
        # 🔥 DEBUG SAFETY (highly recommended)
        # ============================================================
        
        # ============================================================
        # FINAL OUTPUT
        # ============================================================
        return {
            # ===== LLM =====
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,

            # ===== TS =====
            "code": code_pad,

            # 🔥 NORMALIZED (used by model)
            "numeric_value": value_raw_pad,

            # 🔥 RAW (for debugging / eval)
            "numeric_value_raw": value_raw_pad,

            "time_values": time_pad,
            "time_delta_days": time_pad,

            # ===== MASKS =====
            "ts_attn_mask": ts_attn_mask,
            "static_mask": static_mask,
            "numeric_value_mask": numeric_value_mask,
        }

class InferenceCollator:
    def __call__(self, batch):

        input_ids = torch.tensor([b["input_ids"] for b in batch], dtype=torch.long)
        attention_mask = torch.tensor([b["attention_mask"] for b in batch], dtype=torch.long)

        target_code = torch.tensor([b["target_code"] for b in batch], dtype=torch.long)
        target_value = torch.tensor([b["target_value"] for b in batch], dtype=torch.float32)
        target_time = torch.tensor([b["target_time"] for b in batch], dtype=torch.long)
        codes = [torch.tensor(b["code"], dtype=torch.long) for b in batch]
        values = [torch.tensor(b["numeric_value"], dtype=torch.float32) for b in batch]
        times = [torch.tensor(b["time_values"], dtype=torch.float32) for b in batch]

        code_pad = pad_sequence(codes, batch_first=True, padding_value=0)
        value_pad = pad_sequence(values, batch_first=True, padding_value=0.0)
        time_pad = pad_sequence(times, batch_first=True, padding_value=0.0)

        ts_attn_mask = pad_sequence(
            [torch.ones(len(c), dtype=torch.float32) for c in codes],
            batch_first=True,
            padding_value=0,
        )
        static_mask = torch.zeros_like(code_pad, dtype=torch.bool)
        numeric_value_mask = ts_attn_mask.clone()

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "target_code": target_code,
            "target_value": target_value,
            "target_time": target_time,
            "code": code_pad,
            "numeric_value": value_pad,
            "time_values": time_pad,
            "time_delta_days": time_pad,
            "ts_attn_mask": ts_attn_mask,
            "static_mask": static_mask,
            "numeric_value_mask": numeric_value_mask,
        }