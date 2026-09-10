import numpy as np
import pandas as pd
import pickle

import os
DATA_ROOT = os.environ.get("DATA_ROOT", "./data")
class PerformanceEvaluator:
    def __init__(self, min_t=1, max_t=99, ref_lower=None, ref_upper=None):
        self.min_t = min_t
        self.max_t = max_t
        self.ref_lower = ref_lower
        self.ref_upper = ref_upper

    @staticmethod
    def task_success_rate(predictions, ground_truth):
        total = len(predictions)
        correct = sum(1 for pred, gt in zip(predictions, ground_truth) if pred == gt)
        return correct / total if total > 0 else 0.0

    @staticmethod
    def smape(y_true, y_pred):
        y_true, y_pred = np.array(y_true), np.array(y_pred)
        denominator = (np.abs(y_true) + np.abs(y_pred)) / 2
        smape_values = np.zeros_like(y_true, dtype=np.float64)
        valid_mask = denominator != 0
        smape_values[valid_mask] = 100 * np.abs(y_true[valid_mask] - y_pred[valid_mask]) / denominator[valid_mask]
        smape_values[~valid_mask] = 0.0
        return np.mean(smape_values)

    @staticmethod
    def normalized_mae(true, pred, min_v, max_v):
        mae = np.mean(np.abs(true - pred))
        return mae / (max_v - min_v), mae
    
    def calculate_metrics(self, true, pred):
        new_true, new_pred = [], []

        # Mask non-numeric values
        for t, p in zip(true, pred):
            try:
                t_num = float(t)
                p_num = float(p)
                # Explicitly reject NaN in either true or pred
                if np.isnan(t_num) or np.isnan(p_num):
                    continue
                new_true.append(t_num)
                new_pred.append(p_num)
            except (TypeError, ValueError):
                continue

        true = np.array(new_true)
        pred = np.array(new_pred)

        # Debug print
        # print("pred before masking", pred)
        # print("true before masking", true)

        if len(true) == 0:
            print("⚠️ No valid numeric values before percentile")
            return 0, None, None, np.nan, np.nan, np.nan

        # Percentile masking: skip for small sample sizes
        if len(true) <= 2:
            min_v = np.min(true)
            max_v = np.max(true)
            mask = (true == true)  # NaN filtering only
        else:
            min_v, max_v = np.percentile(true, [self.min_t, self.max_t])
            mask = (true >= min_v) & (true <= max_v) & (true == true)

        if self.ref_lower is not None and self.ref_upper is not None:
            ref_mask_abnormal = (true < self.ref_lower) | (true > self.ref_upper)
            mask = mask & ref_mask_abnormal

        true = true[mask]
        pred = pred[mask]

        # Debug print
        # print("pred after masking", pred)
        # print("true after masking", true)
        if len(true) == 0:
            print("⚠️ All values removed after masking")
            return 0, min_v, max_v, np.nan, np.nan, np.nan

        denom = max_v - min_v
        if denom == 0 or len(true) <= 1:
            mae = np.nan
            normalized_mae = np.nan
            smape = np.nan
        else:
            normalized_mae, mae = self.normalized_mae(true, pred, min_v, max_v)
            smape = self.smape(true, pred)

        
        return len(true), min_v, max_v, mae, normalized_mae, smape
    
    
    def calculate(self, path):
        pred_true_data = pickle.load(open(path, "rb"))
        skip_items = {}  # add your two items here
        total_df = []
        
        for item in pred_true_data:
            if item in skip_items:
                print(f"Skipping item: {item}")
                continue
            table = pred_true_data[item]
            if type(table) == list and type(table[0])==dict:
                table = pd.DataFrame(table)
            if 'prev' in table.columns:
                table['pred'] = table['prev']
                table = table.drop(columns=['prev'])
         
            true = list(table['true'].values)
            pred = list(table['pred'].values)

            count, min_v, max_v, mae, normalized_mae, smape = self.calculate_metrics(true, pred)
            
            total_df.append([item, count, min_v, max_v, mae, normalized_mae, smape])

        total_df = pd.DataFrame(total_df, columns=['item', 'count',  'min_v', 'max_v', 'mae', 'nmae', 'smape'])
        valid_df = total_df.dropna(subset=['nmae', 'smape'])
        # valid_df = valid_df[valid_df['count'] >= 4]  # only items with enough samples


            # ── Sanity check ──────────────────────────────────────────
        print(f"Valid items: {len(valid_df)}")
        print(f"Total valid samples: {valid_df['count'].sum()}")
        print(f"NaN pred rate per item:")
        for item, df in pred_true_data.items():
            if not isinstance(df, pd.DataFrame):
                df = pd.DataFrame(df)
            nan_rate = df['pred'].isna().mean()
            total = len(df)
            valid = df['pred'].notna().sum()
            print(f"  {item}: {nan_rate:.1%} NaN ({valid}/{total} valid)")
        # ──────────────────────────────────────────────────────────
        with open(f"{DATA_ROOT}/mimic/valid_results.txt", "w") as f:
            f.write(valid_df.sort_values('nmae', ascending=False).to_string(index=False))
        weighted_nmae = (valid_df['count'] * valid_df['nmae']).sum() / valid_df['count'].sum()
        weighted_smape = (valid_df['count'] * valid_df['smape']).sum() / valid_df['count'].sum()
        return weighted_nmae, weighted_smape
