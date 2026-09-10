import sys
import os

DATA_ROOT = os.environ.get("DATA_ROOT", "./data")
OUTPUT_ROOT = os.environ.get("OUTPUT_ROOT", "./output")
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from datasets import load_from_disk
from tqdm import tqdm
from datetime import datetime
from transformers import get_cosine_schedule_with_warmup
from accelerate import Accelerator
import wandb
from collections import defaultdict  # used in by_code aggregation
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score

from core.data.ts_collate import TSCollator
from core.models.ts_model import TSClassifierModel

# ============================================================
# CONFIG
# ============================================================
import argparse
_parser = argparse.ArgumentParser()
_parser.add_argument("--data", choices=["mimic", "eicu"], default="mimic")
_parser.add_argument("--seed", type=int, default=42)
_parser.add_argument("--no-rope", action="store_true",
                     help="Ablation: disable TimeAwareRoPE in attention")
_parser.add_argument("--full", action="store_true",
                     help="Use full-stay datasets (ts_*_dataset_full)")
_parser.add_argument("--batch-size", type=int, default=256,
                     help="Training batch size")
_parser.add_argument("--max-seq-len", type=int, default=0,
                     help="Truncate sequences to this length (0=no limit; use with --full)")
_parser.add_argument("--filter-seq-len", type=int, default=0,
                     help="Load pre-filtered dataset (ts_*_dataset_maxlen<N>); no collator truncation")
_parser.add_argument("--window-size", type=int, default=None,
                     help="Sliding-window attention size; None=full attention")
_parser.add_argument("--full-attn-every-n", type=int, default=0,
                     help="Hybrid attention: every N-th layer + last layer use full attention (0=disabled)")
_parser.add_argument("--src-seq-len", type=int, default=4096,
                     help="Preprocessing context length; reads from updated_<N>/ (default: 4096)")
_args, _ = _parser.parse_known_args()

_DATASET_DIRS = {
    "mimic": f"{DATA_ROOT}/mimic/updated",
    "eicu":  f"{DATA_ROOT}/eicu/updated",
}
_seq_tag = f"_{_args.src_seq_len}" if _args.src_seq_len != 4096 else ""
_DIR = _DATASET_DIRS[_args.data] + _seq_tag
_full_tag   = "_full" if _args.full else ""
_maxlen_tag = f"_maxlen{_args.filter_seq_len}" if _args.filter_seq_len > 0 else ""

TRAIN_DATA  = f"{_DIR}/ts_train_dataset{_full_tag}{_maxlen_tag}"
VAL_DATA    = f"{_DIR}/ts_val_dataset{_full_tag}{_maxlen_tag}"
TEST_DATA   = f"{_DIR}/ts_test_dataset{_full_tag}{_maxlen_tag}"
STATS_PATH  = f"{_DIR}/event_code_stats{_full_tag}.json"
SAVE_BASE   = f"{OUTPUT_ROOT}/labtop/ts_classifier/{_args.data}"

TOKEN_DIM   = 256
N_HEADS     = 2
N_LAYERS    = 2
N_CLASSES   = 3
BATCH_SIZE  = _args.batch_size
LR          = 3e-4
EPOCHS      = 15
GRAD_CLIP   = 1.0
SEED        = _args.seed


# ============================================================
# HELPERS
# ============================================================

def run_model(m, b):
    return m(
        code=b["code"], numeric_value=b["numeric_value"],
        time_delta_days=b["time_delta_days"],
        numeric_value_mask=b["numeric_value_mask"],
        static_mask=b["static_mask"],
        time_values=b["time_delta_days"],
        ts_attn_mask=b["ts_attn_mask"],
        query_idx=b["query_idx"],
        target_code=b["target_code"],
    )


# ============================================================
# MAIN
# ============================================================
def main():
    accelerator = Accelerator(log_with=None)
    DEVICE = accelerator.device

    ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    rope_tag   = "norope" if _args.no_rope else "rope"
    if _args.filter_seq_len > 0:
        full_tag = f"_maxlen{_args.filter_seq_len}"
    elif _args.full:
        full_tag = f"_full{_args.max_seq_len}"
    else:
        full_tag = ""
    src_tag    = f"_src{_args.src_seq_len}" if _args.src_seq_len != 4096 else ""
    win_tag    = f"_w{_args.window_size}" if _args.window_size else ""
    hybrid_tag = f"_hybrid{_args.full_attn_every_n}" if _args.full_attn_every_n else ""
    save_dir = os.path.join(
        SAVE_BASE,
        f"clf_dim{TOKEN_DIM}_h{N_HEADS}_l{N_LAYERS}_lr{LR}_bs{BATCH_SIZE}_{rope_tag}_seed{SEED}{full_tag}{src_tag}{win_tag}{hybrid_tag}_{ts}"
    )
    os.makedirs(save_dir, exist_ok=True)
    print(f"save dir: {save_dir}")

    with open(STATS_PATH) as f:
        stats = json.load(f)
    num_codes = len(stats)
    print(f"num_codes: {num_codes}")

    collator_max = 0 if _args.filter_seq_len > 0 else _args.max_seq_len
    collator = TSCollator(stats_path=STATS_PATH, max_seq_len=collator_max)

    train_ds = load_from_disk(TRAIN_DATA)
    val_ds   = load_from_disk(VAL_DATA)
    test_ds  = load_from_disk(TEST_DATA)
    print(f"train: {len(train_ds)}  val: {len(val_ds)}  test: {len(test_ds)}")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=2, collate_fn=collator,
                              multiprocessing_context="spawn", persistent_workers=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=2, collate_fn=collator,
                              multiprocessing_context="spawn", persistent_workers=True)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=2, collate_fn=collator,
                              multiprocessing_context="spawn", persistent_workers=True)

    model = TSClassifierModel(
        num_codes=num_codes,
        token_dim=TOKEN_DIM,
        n_heads=N_HEADS,
        n_layers=N_LAYERS,
        n_classes=N_CLASSES,
        window_size=_args.window_size,
        use_rope=not _args.no_rope,
        full_attn_every_n=_args.full_attn_every_n,
    )

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if accelerator.is_main_process:
        print(f"parameters: {n_params:,}")

    optimizer    = torch.optim.AdamW(model.parameters(), lr=LR)
    total_steps  = len(train_loader) * EPOCHS
    warmup_steps = int(0.02 * total_steps)  # 2% warmup ≈ half an epoch
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    model, optimizer, train_loader, val_loader, test_loader, scheduler = accelerator.prepare(
        model, optimizer, train_loader, val_loader, test_loader, scheduler
    )

    if accelerator.is_main_process:
        wandb.init(project="ctc-ts",
                   name=f"{_args.data}_{os.path.basename(save_dir)}",
                   config={
            "token_dim": TOKEN_DIM, "n_heads": N_HEADS, "n_layers": N_LAYERS,
            "n_classes": N_CLASSES, "batch_size": BATCH_SIZE, "lr": LR, "epochs": EPOCHS,
            "seed": SEED, "use_rope": not _args.no_rope,
            "task": "classification", "loss": "cross_entropy",
            "full": _args.full, "max_seq_len": _args.max_seq_len,
        })

    best_val_acc = 0.0

    for epoch in range(EPOCHS):
        # ---- train ----
        model.train()
        total_loss, n_steps = 0.0, 0
        pbar = tqdm(train_loader, desc=f"epoch {epoch} train")
        for batch in pbar:
            logits = run_model(model, batch)
            loss   = F.cross_entropy(logits, batch["target_class"])

            optimizer.zero_grad()
            accelerator.backward(loss)
            accelerator.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            scheduler.step()

            total_loss += loss.item()
            n_steps    += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}")
            if accelerator.is_main_process:
                wandb.log({"train_loss_step": loss.item(), "lr": scheduler.get_last_lr()[0]})

        avg_train = total_loss / n_steps
        if accelerator.is_main_process:
            wandb.log({"train_loss_epoch": avg_train, "epoch": epoch})

        # ---- validate ----
        model.eval()
        val_loss, correct, total_n = 0.0, 0, 0
        val_probs, val_labels = [], []
        with torch.no_grad():
            for batch in val_loader:
                logits = run_model(model, batch)
                val_loss += F.cross_entropy(logits, batch["target_class"]).item()
                preds    = logits.argmax(dim=-1)
                correct  += (preds == batch["target_class"]).sum().item()
                total_n  += len(preds)
                val_probs.append(F.softmax(logits, dim=-1).cpu().numpy())
                val_labels.append(batch["target_class"].cpu().numpy())

        avg_val  = val_loss / len(val_loader)
        val_acc  = correct / total_n
        val_probs_np  = np.concatenate(val_probs)
        val_labels_np = np.concatenate(val_labels)
        try:
            val_auc = roc_auc_score(val_labels_np, val_probs_np, multi_class="ovr", average="macro")
        except ValueError:
            val_auc = float("nan")
        if accelerator.is_main_process:
            wandb.log({"val_loss": avg_val, "val_acc": val_acc, "val_auc": val_auc, "epoch": epoch})
        print(f"epoch {epoch}  train={avg_train:.4f}  val_loss={avg_val:.4f}  val_acc={val_acc:.4f}  val_auc={val_auc:.4f}")

        if val_acc > best_val_acc and accelerator.is_main_process:
            best_val_acc = val_acc
            ckpt_path = os.path.join(save_dir, "best_model.pt")
            raw_model = accelerator.unwrap_model(model)
            torch.save({
                "model": raw_model.state_dict(),
                "epoch": epoch,
                "val_acc": val_acc,
                "val_loss": avg_val,
                "cfg": {
                    "token_dim": TOKEN_DIM, "n_heads": N_HEADS, "n_layers": N_LAYERS,
                    "n_classes": N_CLASSES, "use_rope": not _args.no_rope,
                    "window_size": _args.window_size,
                    "full_attn_every_n": _args.full_attn_every_n,
                },
            }, ckpt_path)
            print(f"  saved -> {ckpt_path}  (val_acc={val_acc:.4f})")

    # ---- test evaluation (main process only) ----
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        raw_model = accelerator.unwrap_model(model)
        ckpt = torch.load(os.path.join(save_dir, "best_model.pt"), map_location="cpu")
        raw_model.load_state_dict(ckpt["model"])
        raw_model = raw_model.to(DEVICE)
        raw_model.eval()

        all_preds, all_labels, all_probs = [], [], []
        by_code = defaultdict(lambda: {"preds": [], "labels": []})

        with torch.no_grad():
            for batch in tqdm(test_loader, desc="test"):
                batch = {k: v.to(DEVICE) if isinstance(v, torch.Tensor) else v
                         for k, v in batch.items()}
                logits = run_model(raw_model, batch)
                preds  = logits.argmax(dim=-1)
                all_probs.append(F.softmax(logits, dim=-1).cpu().numpy())
                for i in range(len(preds)):
                    code = int(batch["target_code"][i])
                    p    = int(preds[i].item())
                    l    = int(batch["target_class"][i].item())
                    by_code[code]["preds"].append(p)
                    by_code[code]["labels"].append(l)
                    all_preds.append(p)
                    all_labels.append(l)
        all_probs = np.concatenate(all_probs)

        all_preds  = np.array(all_preds)
        all_labels = np.array(all_labels)

        acc         = accuracy_score(all_labels, all_preds)
        macro_f1    = f1_score(all_labels, all_preds, average="macro",    zero_division=0)
        weighted_f1 = f1_score(all_labels, all_preds, average="weighted", zero_division=0)
        try:
            test_auc = roc_auc_score(all_labels, all_probs, multi_class="ovr", average="macro")
        except (ValueError, TypeError):
            test_auc = float("nan")

        print(f"\n=== test results ===")
        print(f"  accuracy   : {acc:.4f}")
        print(f"  macro F1   : {macro_f1:.4f}")
        print(f"  weighted F1: {weighted_f1:.4f}")
        print(f"  macro AUC  : {test_auc:.4f}")

        for c, name in enumerate(["low", "normal", "high"]):
            mask = all_labels == c
            if mask.sum() > 0:
                class_acc = (all_preds[mask] == c).mean()
                print(f"  {name:6s} acc ({mask.sum():6d} samples): {class_acc:.4f}")

        wandb.log({"test_acc": acc, "test_macro_f1": macro_f1, "test_weighted_f1": weighted_f1, "test_auc": test_auc})
        wandb.finish()


if __name__ == "__main__":
    main()
