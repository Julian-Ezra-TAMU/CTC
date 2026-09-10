import sys
import os

DATA_ROOT = os.environ.get("DATA_ROOT", "./data")
OUTPUT_ROOT = os.environ.get("OUTPUT_ROOT", "./output")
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
from core.data.collate import InferenceCollator
from torch.utils.data import DataLoader
from core.models.labtop_baseline_inference import run_inference
import torch
@hydra.main(config_path="../config", config_name="our_config", version_base="1.3")
def main(cfg):

    dataset_path = f"{DATA_ROOT}/mimic/final_test_dataset"
    model_path = f"{OUTPUT_ROOT}/labtop/trained_models/mimiciv/Our_model/64_lr0.0001_seed42_20260428_094221/best_model/checkpoint.pt"
    tokenizer_path = f"{DATA_ROOT}/mimic/tokenizer_with_ts"
    output_path = f"{OUTPUT_ROOT}/labtop/trained_models/mimiciv/Our_model/64_lr0.0001_seed42_20260428_094221/inference_results.json"
    DEVICE ="cuda"
    ds = load_from_disk(dataset_path)

    

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    with open(cfg.paths.stats) as f:
        stats = json.load(f)

    num_codes = len(stats)

    # =========================
    # MODEL
    # =========================
    model = LabTOP_TSModel(cfg, tokenizer, ts_vocab_size=num_codes)
    checkpoint = torch.load(model_path, map_location="cpu")
    model.load_state_dict(checkpoint["model"], strict=False)

    model = model.to(DEVICE)
    model.eval()
    collator = InferenceCollator()

    dataloader = DataLoader(
        ds,
        batch_size=256,
        shuffle=False,
        collate_fn=collator
    )

    code_to_unit = {s["code_id"]: s["unit"] for s in stats}
    run_inference(model, tokenizer, dataloader, output_path, code_to_unit)


if __name__ == "__main__":
    main()