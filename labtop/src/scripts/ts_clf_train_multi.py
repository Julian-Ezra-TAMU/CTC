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
import wandb
from collections import defaultdict
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score
from accelerate import Accelerator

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
                     help="Per-device training batch size")
_parser.add_argument("--max-seq-len", type=int, default=0,
                     help="Truncate sequences to this length (0=no limit; use with --full)")
_parser.add_argument("--filter-seq-len", type=int, default=0,
                     help="Load pre-filtered dataset (ts_*_dataset_maxlen<N>); no collator truncation")
_parser.add_argument("--n-layers", type=int, default=2,
                     help="Number of transformer layers")
_parser.add_argument("--token-dim", type=int, default=256,
                     help="Token embedding dimension")
_parser.add_argument("--n-heads", type=int, default=8,
                     help="Number of attention heads")
_parser.add_argument("--window-size", type=int, default=None,
                     help="Sliding-window attention size; None=full attention")
_parser.add_argument("--full-attn-every-n", type=int, default=0,
                     help="Hybrid attention: every N-th layer + last layer use full attention (0=disabled)")
_parser.add_argument("--src-seq-len", type=int, default=4096,
                     help="Preprocessing context length; reads from updated_<N>/ (default: 4096)")
_parser.add_argument("--balanced", action="store_true",
                     help="Load per-lab balanced dataset (appends _balanced suffix)")
_parser.add_argument("--frac", type=int, default=0,
                     help="Load frac-subsampled dataset (e.g. 10 → _frac10 suffix)")
_parser.add_argument("--no-compile", action="store_true",
                     help="Skip torch.compile (useful when compile OOMs on multi-GPU)")
_parser.add_argument("--cap", type=str, default="",
                     help="Load cap-subsampled dataset (e.g. '6M' → _cap6M suffix)")
_parser.add_argument("--lr", type=float, default=3e-4,
                     help="Peak learning rate")
_parser.add_argument("--grad-accum", type=int, default=1,
                     help="Gradient accumulation steps (multiplies effective batch size)")
_parser.add_argument("--resume", type=str, default="",
                     help="Path to best_model.pt checkpoint to resume training from")
_parser.add_argument("--rope-base", type=float, default=10000.0,
                     help="RoPE base frequency (default 10000; try 1000 for shorter time scales)")
_parser.add_argument("--rope-index", action="store_true",
                     help="Use token position index for RoPE instead of real elapsed time")
_parser.add_argument("--no-pos", action="store_true",
                     help="Disable all positional encoding (no RoPE)")
_args, _ = _parser.parse_known_args()

_DATASET_DIRS = {
    "mimic": f"{DATA_ROOT}/mimic/updated",
    "eicu":  f"{DATA_ROOT}/eicu/updated",
}
_seq_tag      = f"_{_args.src_seq_len}" if _args.src_seq_len != 4096 else ""
_DIR          = _DATASET_DIRS[_args.data] + _seq_tag
_full_tag     = "_full" if _args.full else ""
_maxlen_tag   = f"_maxlen{_args.filter_seq_len}" if _args.filter_seq_len > 0 else ""
_balanced_tag = "_balanced" if _args.balanced else ""
_frac_tag     = f"_frac{_args.frac}" if _args.frac > 0 else ""
_trunc_tag    = f"_trunc{_args.filter_seq_len}" if (_args.filter_seq_len > 0 and _args.cap) else ""
_cap_tag      = f"_cap{_args.cap}" if _args.cap else ""

# --cap implies the trunc variant of the dataset; without --cap fall back to maxlen
if _args.cap and _args.filter_seq_len > 0:
    _ds_len_tag = _trunc_tag + _cap_tag
else:
    _ds_len_tag = _maxlen_tag

TRAIN_DATA  = f"{_DIR}/ts_train_dataset{_full_tag}{_ds_len_tag}{_balanced_tag}{_frac_tag}"
VAL_DATA    = f"{_DIR}/ts_val_dataset{_full_tag}{_ds_len_tag}{_balanced_tag}{_frac_tag}"
TEST_DATA   = f"{_DIR}/ts_test_dataset{_full_tag}{_ds_len_tag}{_balanced_tag}{_frac_tag}"
STATS_PATH  = f"{_DIR}/event_code_stats{_full_tag}.json"
SAVE_BASE   = f"{OUTPUT_ROOT}/labtop/ts_classifier/{_args.data}"

TOKEN_DIM   = _args.token_dim
N_HEADS     = _args.n_heads
N_LAYERS    = _args.n_layers
N_CLASSES   = 3
BATCH_SIZE  = _args.batch_size  # per-device
LR          = _args.lr
EPOCHS      = 15
GRAD_CLIP   = 1.0
GRAD_ACCUM  = _args.grad_accum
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
    accelerator = Accelerator(mixed_precision="bf16", gradient_accumulation_steps=GRAD_ACCUM)
    is_main = accelerator.is_main_process

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    rope_base_tag = f"_ropebase{int(_args.rope_base)}" if _args.rope_base != 10000.0 else ""
    if _args.no_pos:
        rope_tag = "nopos"
    elif _args.rope_index:
        rope_tag = "ropeindex"
    elif _args.no_rope:
        rope_tag = "norope"
    else:
        rope_tag = "rope"
    if _args.filter_seq_len > 0:
        full_tag = f"_maxlen{_args.filter_seq_len}"
    elif _args.full:
        full_tag = f"_full{_args.max_seq_len}"
    else:
        full_tag = ""
    src_tag    = f"_src{_args.src_seq_len}" if _args.src_seq_len != 4096 else ""
    win_tag    = f"_w{_args.window_size}" if _args.window_size else ""
    hybrid_tag = f"_hybrid{_args.full_attn_every_n}" if _args.full_attn_every_n else ""
    cap_tag    = f"_cap{_args.cap}" if _args.cap else ""
    save_dir = os.path.join(
        SAVE_BASE,
        f"clf_dim{TOKEN_DIM}_h{N_HEADS}_l{N_LAYERS}_lr{LR}_bs{BATCH_SIZE}_{rope_tag}_seed{SEED}{full_tag}{src_tag}{win_tag}{hybrid_tag}{cap_tag}{rope_base_tag}_{ts}"
    )
    if is_main:
        os.makedirs(save_dir, exist_ok=True)
        print(f"save dir: {save_dir}")

    with open(STATS_PATH) as f:
        stats = json.load(f)
    num_codes = len(stats)
    if is_main:
        print(f"num_codes: {num_codes}")

    collator_max = 0 if _args.filter_seq_len > 0 else _args.max_seq_len
    collator = TSCollator(stats_path=STATS_PATH, max_seq_len=collator_max)

    train_ds = load_from_disk(TRAIN_DATA)
    val_ds   = load_from_disk(VAL_DATA)
    test_ds  = load_from_disk(TEST_DATA)
    if is_main:
        print(f"train: {len(train_ds)}  val: {len(val_ds)}  test: {len(test_ds)}")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=16, collate_fn=collator, pin_memory=True,
                              prefetch_factor=2, multiprocessing_context="spawn",
                              persistent_workers=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=16, collate_fn=collator, pin_memory=True,
                              prefetch_factor=2, multiprocessing_context="spawn",
                              persistent_workers=True)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=16, collate_fn=collator, pin_memory=True,
                              prefetch_factor=2, multiprocessing_context="spawn",
                              persistent_workers=True)

    use_rope = not (_args.no_rope or _args.no_pos)
    model = TSClassifierModel(
        num_codes=num_codes,
        token_dim=TOKEN_DIM,
        n_heads=N_HEADS,
        n_layers=N_LAYERS,
        n_classes=N_CLASSES,
        window_size=_args.window_size,
        use_rope=use_rope,
        full_attn_every_n=_args.full_attn_every_n,
        rope_base=_args.rope_base,
        rope_index=_args.rope_index,
    )

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if is_main:
        print(f"parameters: {n_params:,}")

    if not _args.no_compile:
        model = torch.compile(model)

    optimizer    = torch.optim.AdamW(model.parameters(), lr=LR)
    total_steps  = len(train_loader) * EPOCHS
    warmup_steps = int(0.02 * total_steps)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    accelerator.wait_for_everyone()  # sync before DDP init — slow spawn workers can desync ranks

    model, optimizer, train_loader, val_loader, test_loader, scheduler = accelerator.prepare(
        model, optimizer, train_loader, val_loader, test_loader, scheduler
    )

    if is_main:
        wandb.init(project="ctc-ts",
                   entity=None,
                   mode="online",
                   name=f"{_args.data}_{os.path.basename(save_dir)}",
                   config={
            "token_dim": TOKEN_DIM, "n_heads": N_HEADS, "n_layers": N_LAYERS,
            "n_classes": N_CLASSES,
            "batch_size_per_device": BATCH_SIZE,
            "effective_batch_size": BATCH_SIZE * accelerator.num_processes,
            "lr": LR, "epochs": EPOCHS, "seed": SEED, "use_rope": not _args.no_rope,
            "task": "classification", "loss": "cross_entropy",
            "num_gpus": accelerator.num_processes,
            "full": _args.full, "max_seq_len": _args.max_seq_len,
            "rope_base": _args.rope_base, "rope_index": _args.rope_index,
            "no_pos": _args.no_pos,
        })

    accelerator.wait_for_everyone()  # sync after wandb init before training starts
    best_val_acc = 0.0
    start_epoch  = 0

    if _args.resume:
        ckpt = torch.load(_args.resume, map_location="cpu")
        accelerator.unwrap_model(model).load_state_dict(ckpt["model"])
        start_epoch  = ckpt["epoch"] + 1
        best_val_acc = ckpt.get("val_acc", 0.0)
        if is_main:
            print(f"Resumed from {_args.resume}  epoch={ckpt['epoch']}  val_acc={best_val_acc:.4f}  starting epoch {start_epoch}")

    for epoch in range(start_epoch, EPOCHS):
        # ---- train ----
        model.train()
        total_loss, n_steps = 0.0, 0
        pbar = tqdm(train_loader, desc=f"epoch {epoch} train", disable=not is_main)
        for batch in pbar:
            with accelerator.accumulate(model):
                logits = run_model(model, batch)
                loss   = F.cross_entropy(logits, batch["target_class"])
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            total_loss += loss.item()
            n_steps    += 1
            if is_main:
                pbar.set_postfix(loss=f"{loss.item():.4f}")
                wandb.log({"train_loss_step": loss.item(), "lr": scheduler.get_last_lr()[0]})

        avg_train = total_loss / n_steps
        if is_main:
            wandb.log({"train_loss_epoch": avg_train, "epoch": epoch})

        # ---- validate ----
        model.eval()
        val_loss, correct, total_n = 0.0, 0, 0
        val_probs_list, val_labels_list = [], []
        with torch.no_grad():
            for batch in val_loader:
                logits = run_model(model, batch)
                val_loss += F.cross_entropy(logits, batch["target_class"]).item()
                preds    = logits.argmax(dim=-1)

                all_preds_g, all_labels_g = accelerator.gather_for_metrics(
                    (preds, batch["target_class"])
                )
                all_logits_g = accelerator.gather_for_metrics(logits)

                correct  += (all_preds_g == all_labels_g).sum().item()
                total_n  += len(all_preds_g)
                val_probs_list.append(F.softmax(all_logits_g, dim=-1).cpu().numpy())
                val_labels_list.append(all_labels_g.cpu().numpy())

        avg_val  = val_loss / len(val_loader)
        val_acc  = correct / total_n
        val_probs_np  = np.concatenate(val_probs_list)
        val_labels_np = np.concatenate(val_labels_list)
        try:
            val_auc = roc_auc_score(val_labels_np, val_probs_np, multi_class="ovr", average="macro")
        except ValueError:
            val_auc = float("nan")

        if is_main:
            wandb.log({"val_loss": avg_val, "val_acc": val_acc, "val_auc": val_auc, "epoch": epoch})
            print(f"epoch {epoch}  train={avg_train:.4f}  val_loss={avg_val:.4f}  val_acc={val_acc:.4f}  val_auc={val_auc:.4f}")

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                ckpt_path = os.path.join(save_dir, "best_model.pt")
                unwrapped = accelerator.unwrap_model(model)
                torch.save({
                    "model": unwrapped.state_dict(),
                    "epoch": epoch,
                    "val_acc": val_acc,
                    "val_loss": avg_val,
                    "cfg": {
                        "token_dim": TOKEN_DIM, "n_heads": N_HEADS, "n_layers": N_LAYERS,
                        "n_classes": N_CLASSES, "use_rope": not _args.no_rope,
                        "window_size": _args.window_size,
                        "full_attn_every_n": _args.full_attn_every_n,
                        "n_layers": N_LAYERS,
                    },
                }, ckpt_path)
                print(f"  saved -> {ckpt_path}  (val_acc={val_acc:.4f})")

    # ---- test evaluation ----
    accelerator.wait_for_everyone()
    if is_main:
        ckpt = torch.load(os.path.join(save_dir, "best_model.pt"), map_location="cpu")
        unwrapped = accelerator.unwrap_model(model)
        unwrapped.load_state_dict(ckpt["model"])
    model.eval()

    all_preds_list, all_labels_list, all_probs_list = [], [], []
    by_code = defaultdict(lambda: {"preds": [], "labels": []})

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="test", disable=not is_main):
            logits = run_model(model, batch)
            preds  = logits.argmax(dim=-1)

            all_logits_g, all_preds_g, all_labels_g, all_codes_g = accelerator.gather_for_metrics(
                (logits, preds, batch["target_class"], batch["target_code"])
            )

            all_probs_list.append(F.softmax(all_logits_g, dim=-1).cpu().numpy())
            for i in range(len(all_preds_g)):
                code = int(all_codes_g[i])
                p    = int(all_preds_g[i].item())
                l    = int(all_labels_g[i].item())
                by_code[code]["preds"].append(p)
                by_code[code]["labels"].append(l)
                all_preds_list.append(p)
                all_labels_list.append(l)

    if is_main:
        all_probs  = np.concatenate(all_probs_list)
        all_preds  = np.array(all_preds_list)
        all_labels = np.array(all_labels_list)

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
