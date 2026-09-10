# scripts/train.py
import sys
import os
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)
import hydra
import json
from omegaconf import DictConfig

from core.models.ctc_encoder import LabTOP_TSModel
from core.models.labtop_baseline_trainer import Trainer
from core.utils.helpers import get_tokenizer
from datasets import load_from_disk
from transformers import AutoTokenizer

@hydra.main(config_path="../config", config_name="our_config", version_base="1.3")
def main(cfg: DictConfig):

    # =========================
    # TOKENIZER
    # =========================
    #tokenizer = get_tokenizer(cfg)
    tokenizer = AutoTokenizer.from_pretrained(cfg.paths.tokenizer)
    # =========================
    # DATA
    # =========================
    train_ds = load_from_disk(cfg.paths.train_data)
    val_ds   = load_from_disk(cfg.paths.val_data)

    # =========================
    # NUM_CODES
    # =========================
    with open(cfg.paths.stats) as f:
        stats = json.load(f)

    num_codes = len(stats)

    # =========================
    # MODEL
    # =========================
    model = LabTOP_TSModel(cfg, tokenizer, ts_vocab_size=num_codes)

    # =========================
    # TRAINER
    # =========================
    trainer = Trainer(
        cfg,
        model,
        tokenizer,
        train_ds,
        val_ds,
    )

    trainer.train()


if __name__ == "__main__":
    main()