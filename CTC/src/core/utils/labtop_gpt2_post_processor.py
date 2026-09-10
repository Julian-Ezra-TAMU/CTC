import os
import re
import pickle
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from pathlib import Path
from datetime import datetime

DATA_ROOT = os.environ.get("DATA_ROOT", "./data")
OUTPUT_ROOT = os.environ.get("OUTPUT_ROOT", "./output")
class PostProcessor:
    def __init__(self, cfg, tokenizer):
        self.cfg = cfg
        self.tokenizer = tokenizer
        self.item_num_dict = {}
        self.item_text_dict = {}

        # Separator regex pattern based on timeoffset setting
        self.sep_info = self._init_separator()

        # Load representative bucket values if using num_bucket
        if cfg.data.num_bucket:
            self.representative_values = self._load_representative_values()

        # Load unit-of-measure set if available
        self.valueuom_set = self._load_uom_set()

    def _init_separator(self):
        if self.cfg.data.timeoffset == 'gap':
            return ']'
        if self.cfg.data.add_weekday:
            return r'\[DAY_\d+\] \[[A-Z]{3}\] \[\d{2}h\] \[\d{2}m\]'
        return r'\[DAY_\d+\] \[\d{2}h\] \[\d{2}m\]'

    def _extract_unit(self, text):
        """Extract the unit suffix after the leading number from a text string."""
        text = text.replace('[PAD]', '').replace('|endofevent|', '').strip()
        text = re.sub(r'(\d+)\.\s+(\d+)', r'\1.\2', text)
        text = text.replace(' ', '').replace('##', '').lower()
        
        m = re.match(r'^[-+]?\d*\.?\d+(.*)', text)
        if not m:
            return None
        suffix = m.group(1).strip()
        return suffix if suffix else None  # None means bare number, no unit

    def _load_representative_values(self):
        with open(f"{self.cfg.data_path}/representative_values_{self.cfg.data.num_bucket_num}", "rb") as f:
            raw = pickle.load(f)
        return {(k[0], k[1].replace(" ", "")): v for k, v in raw.items()}

    def _load_uom_set(self):
        path = os.environ.get("VALUEUOM_PATH", f"{DATA_ROOT}/{self.cfg.data_name}/valueuom.pkl")
        if os.path.exists(path):
            with open(path, "rb") as f:
                return list(pickle.load(f))
        return None

    def _parse_numeric(self, text):
        text = text.replace('[PAD]', '')
        # Fix spaced decimals from tokenizer: "13. 8" → "13.8"
        text = re.sub(r'(\d+)\.\s+(\d+)', r'\1.\2', text)
        text = text.replace(' ', '')

        for uom in self.valueuom_set or []:
            key = uom.lower().replace(' ', '')
            if key in text.lower():
                text = re.sub(re.escape(key), '', text, flags=re.IGNORECASE)
                break

        text = text.replace('##', '')  # strip BPE subword prefix

        nums = re.findall(r"[-+]?\d*\.\d+|\d+", text)
        if len(nums) == 2 and re.search(r'\d-\d', text):
            return (float(nums[0]) + float(nums[1])) / 2, True
        elif len(nums) == 1:
            return float(nums[0]), True
        return text, False

    def _estimate_bucket(self, item_key, prob_dict):
        """Estimate mean value using softmax-weighted representative values."""
        name = item_key.split('labevents')[-1].strip()
        means = self.representative_values.get(('labevents', name.replace(' ', '')), {})
        score = sum(prob_dict.get(f'[NUM_{n}]', 0) * means.get(n, 0)
                    for n in range(1, self.cfg.data.num_bucket_num + 1))
        return score, True

    def _record(self, prompt, result, label, prev, prob_dict):
        prompt = prompt.replace('[PAD]', '').strip()
        item_key = re.split(self.sep_info, prompt)[-1].strip()
        result, prev = result.replace(' ', ''), prev.replace(' ', '')
        label = label.item() if isinstance(label, torch.Tensor) else label.replace('[PAD]', '').strip()

        # Strip item name prefix from label
        if isinstance(label, str) and item_key:
            item_name = item_key.split('labevents')[-1].strip()
            label = re.sub(re.escape(item_name), '', label, flags=re.IGNORECASE).strip()

        # Extract expected unit from label AFTER item name strip but BEFORE numeric parse
        expected_unit = self._extract_unit(label)
        #print(expected_unit, label)
        # Filtering conditions
        if self.cfg.data.only_top_10 and item_key.split('labevents')[-1].strip() not in self.cfg.data.item_list:
            return
        if self.cfg.test.exclude_first_event and prev == '':
            return
        if self.cfg.test.only_first_event and prev != '':
            return

        # Parse and classify
        if self.cfg.data.num_bucket:
            pred, pred_ok = self._estimate_bucket(item_key, prob_dict)
            true, true_ok = label, True
            prev_val, _ = self._parse_numeric(prev)
        else:
            pred, pred_ok = self._parse_numeric(result)
            true, true_ok = self._parse_numeric(label)
            prev_val, _ = self._parse_numeric(prev)

            # Unit gate: if label has a unit, generated text must contain it
            
            if pred_ok and expected_unit is not None and expected_unit != "":
                result_normalized = result.lower().replace(' ', '')
                m = re.match(r'^[-+]?\d*\.?\d+(.*)', result_normalized)
                pred_unit = m.group(1).strip() if m else ""
                if pred_unit != expected_unit:
                    pred, pred_ok = result, False

        # Store
        target = self.item_num_dict if true_ok else self.item_text_dict
        if item_key not in target:
            target[item_key] = {
                "pred_values": [], "true_values": [],
                "prev_values": [], "mean_prev_values": [],
                "generated_texts": []
            }
        target[item_key]["pred_values"].append(pred if pred_ok else np.nan)
        target[item_key]["true_values"].append(true)
        target[item_key]["generated_texts"].append(result)

    def post_process(self, results, data_path):
        """Aggregate results per item and save as pickle."""
        for r in tqdm(results):
            self._record(
                r['prompt'],
                r['generated_text'],
                r['label_text'],
                r['previous_text'],
                r.get('prob_dict')
            )

        pred_true_dict = {
            k: pd.DataFrame({
                "generated": v['generated_texts'],
                "true": v['true_values'],
                "pred": v['pred_values']
            })
            for k, v in self.item_num_dict.items()
        }

        with open(f"{DATA_ROOT}/mimic/pred_true_details.txt", "w") as f:
            for item_key, df in pred_true_dict.items():
                f.write(f"\n{item_key} (n={len(df)})\n")
                f.write(df.to_string(index=False))
                f.write("\n")

        # Base directory
        base_dir = f"{OUTPUT_ROOT}/labtop/evaluation/inference_results"

        # Robust model name
        model_dir = Path(self.cfg.test.model_path).name

        # Optional debug tag
        if self.cfg.mode.debugging_mode:
            model_dir += "_debug"

        # Timestamp for uniqueness
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Final experiment directory
        exp_dir = os.path.join(base_dir, f"{model_dir}_{timestamp}")
        os.makedirs(exp_dir, exist_ok=True)

        # File paths
        pred_path = os.path.join(exp_dir, "pred.pkl")
        raw_path = os.path.join(exp_dir, "raw.pkl")

        # Save
        with open(pred_path, "wb") as f:
            pickle.dump(pred_true_dict, f)

        with open(raw_path, "wb") as f:
            pickle.dump(results, f)

        print(f"✅ Pred saved to: {pred_path}")
        print(f"✅ Raw results saved to: {raw_path}")

        return pred_path