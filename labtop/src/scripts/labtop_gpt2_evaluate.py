import yaml
import torch
import os
import sys
import hydra
from accelerate import Accelerator
from omegaconf import DictConfig
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

from core.models.labtop_gpt2_model import LabTOPModel
from core.models.labtop_gpt2_inference import Inference
from core.utils.labtop_gpt2_metrics import PerformanceEvaluator
from core.utils.labtop_gpt2_logging import get_logger

@hydra.main(config_path="../config", config_name="config", version_base="1.3")
def evaluate(cfg:DictConfig):
    # Initialize inference
    accelerator = Accelerator()
    inference = Inference(cfg)
    logger = get_logger("evaluate")
    if accelerator.is_main_process:
        print(cfg)
    save_path = inference.predict()

    # Compute metrics
    evaluator = PerformanceEvaluator()
    weighted_nmae, weighted_smape = evaluator.calculate(save_path)

    # Log results
    logger.info("Evaluation Results:")
    logger.info(f"Weighted NMAE: {weighted_nmae}")
    logger.info(f"Weighted SMAPE: {weighted_smape}")

if __name__ == "__main__":
    evaluate()