import os
import pickle
import torch
import numpy as np
from tqdm import tqdm
from pathlib import Path
import random
import json
from core.utils.helpers import get_tokenizer, make_dataset
from core.utils.labtop_gpt2_post_processor import PostProcessor
from torch.utils.data import Subset
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch.nn.functional as F
from safetensors.torch import load_file

DATA_ROOT = os.environ.get("DATA_ROOT", "./data")
class CustomEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, torch.Tensor):
            return obj.detach().cpu().tolist()
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)
def collate_fn(batch):
    prompt_tokens, label_token, prev_token, mean_prev = zip(*batch)

    # PAD everything that can be variable length
    prompt_tokens = torch.nn.utils.rnn.pad_sequence(
        prompt_tokens,
        batch_first=True,
        padding_value=0
    )

    prev_token = torch.nn.utils.rnn.pad_sequence(
        prev_token,
        batch_first=True,
        padding_value=0
    )

    label_token = torch.nn.utils.rnn.pad_sequence(
        label_token,
        batch_first=True,
        padding_value=0
    )

    mean_prev = torch.tensor(mean_prev)

    return prompt_tokens, label_token, prev_token, mean_prev

class Inference:
    def __init__(self, cfg):
        self.cfg = cfg
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(f"{DATA_ROOT}/mimic/tokenizer_with_ts")
        self.model = self._load_local_model()
        
    def _load_local_model(self):
        print(f"Loading model from {self.cfg.test.model_path}")

        from core.models.labtop_gpt2_model import LabTOPModel
        from safetensors.torch import load_file

        # -----------------------------
        # 1. Build tokenizer (deterministic)
        # -----------------------------
        self.tokenizer = get_tokenizer(self.cfg)

        vocab_size = len(self.tokenizer)
        print(f"Tokenizer vocab size: {vocab_size}")

        # -----------------------------
        # 2. Initialize model (MUST match vocab size)
        # -----------------------------
        model = LabTOPModel(self.cfg, self.tokenizer)

        # 🔍 Sanity check (VERY IMPORTANT)

        # -----------------------------
        # 3. Load weights
        # -----------------------------
        weights_path = os.path.join(self.cfg.test.model_path, "model.safetensors")

        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"❌ Weights not found at {weights_path}")

        state_dict = load_file(weights_path)

        missing, unexpected = model.load_state_dict(state_dict, strict=False)

        print(f"Missing keys: {len(missing)}")
        print(f"Unexpected keys: {len(unexpected)}")

        # 🔍 Print details if anything is off
        if len(missing) > 0:
            print("⚠️ Missing keys:")
            for k in missing:
                print("  ", k)

        if len(unexpected) > 0:
            print("⚠️ Unexpected keys:")
            for k in unexpected:
                print("  ", k)

        # -----------------------------
        # 4. Move to device
        # -----------------------------
        model = model.to(self.device)
        model.eval()

        print("✅ Model loaded successfully")

        return model

    def _get_stop_token_ids(self):
        """중지 토큰 ID 가져오기"""
        if self.cfg.data.add_end_of_event:
            stop_tokens = ['|endofevent|']
        else:
            stop_tokens = [f'[DAY_{i}]' for i in range(1, self.cfg.data.max_day_len + 1)]
            
        stop_token_ids = []
        for token in stop_tokens:
            token_ids = self.tokenizer.encode(token, add_special_tokens=False)
            if token_ids:
                stop_token_ids.append(token_ids[0])
        return stop_token_ids

    @torch.no_grad()
    def generate_batch(self, input_ids, max_new_tokens=50, temperature=0.0):
        """Batched greedy decoding for custom model"""

        input_ids = input_ids.to(self.device)
        stop_token_ids = self._get_stop_token_ids()

        batch_size = input_ids.size(0)
        generated = input_ids.clone()

        for _ in range(max_new_tokens):
            outputs = self.model(generated)
            logits = outputs.logits if hasattr(outputs, 'logits') else outputs

            next_token_logits = logits[:, -1, :]

            if temperature == 0.0:
                next_tokens = torch.argmax(next_token_logits, dim=-1)
            else:
                probs = F.softmax(next_token_logits / temperature, dim=-1)
                next_tokens = torch.multinomial(probs, num_samples=1).squeeze(-1)

            next_tokens = next_tokens.unsqueeze(-1)

            generated = torch.cat([generated, next_tokens], dim=1)

            # Stop if ALL sequences hit stop token
            if all(token.item() in stop_token_ids for token in next_tokens):
                break

            # truncate for memory
            if generated.size(1) > self.cfg.get('max_sequence_length', 2048):
                generated = generated[:, -self.cfg.get('max_sequence_length', 2048):]

        return generated
    @torch.no_grad()
    def generate_text(self, prompt_tokens, max_new_tokens=50, temperature=0.0):
        """로컬 텍스트 생성"""
        input_ids = torch.tensor([prompt_tokens], device=self.device)
        stop_token_ids = self._get_stop_token_ids()
        
        generated_tokens = []
        
        for _ in range(max_new_tokens):
            # 모델 예측
            with torch.no_grad():
                outputs = self.model(input_ids)
                logits = outputs.logits if hasattr(outputs, 'logits') else outputs
                
            # 다음 토큰 예측
            next_token_logits = logits[0, -1, :]
            
            if temperature == 0.0:
                # Greedy sampling
                next_token_id = torch.argmax(next_token_logits, dim=-1)
            else:
                # Temperature sampling
                next_token_logits = next_token_logits / temperature
                probs = F.softmax(next_token_logits, dim=-1)
                next_token_id = torch.multinomial(probs, num_samples=1)
                
            next_token_id = next_token_id.item()
            
            # 중지 조건 확인
            if next_token_id in stop_token_ids or next_token_id == self.tokenizer.eos_token_id:
                break
                
            generated_tokens.append(next_token_id)
            
            # 입력에 새 토큰 추가
            input_ids = torch.cat([
                input_ids, 
                torch.tensor([[next_token_id]], device=self.device)
            ], dim=1)
            
            # 메모리 절약을 위한 길이 제한
            if input_ids.size(1) > self.cfg.get('max_sequence_length', 2048):
                input_ids = input_ids[:, -self.cfg.get('max_sequence_length', 2048):]
                
        return generated_tokens

    @torch.no_grad() 
    def get_token_probabilities(self, prompt_tokens, target_token_ids):
        """특정 토큰들의 확률 계산"""
        input_ids = torch.tensor([prompt_tokens], device=self.device)
        
        with torch.no_grad():
            outputs = self.model(input_ids)
            logits = outputs.logits if hasattr(outputs, 'logits') else outputs
            
        next_token_logits = logits[0, -1, :]
        probs = F.softmax(next_token_logits, dim=-1)
        
        prob_dict = {}
        for token_id in target_token_ids:
            token_text = self.tokenizer.decode([token_id], skip_special_tokens=False)
            prob_dict[token_text] = probs[token_id].item()
            
        return prob_dict

    def run_inference(self, dataset):
        """Single-sample autoregressive inference (NO padding, correct for your model)"""

        results = []
        
        for sample in tqdm(dataset, desc="Running single-sample inference"):
            prompt_token, label_token, prev_token, mean_prev = sample
            # check first 3 samples raw
            
            # -----------------------------
            # Convert to list (important)
            # -----------------------------
            prompt_tokens = prompt_token.tolist()
            #print(self.tokenizer.decode(prompt_token, add_special_tokens=False))
            # -----------------------------
            # Generate tokens
            # -----------------------------
            generated_tokens = self.generate_text(
                prompt_tokens,
                max_new_tokens=self.cfg.test.get('max_new_tokens', 20),
                temperature=self.cfg.test.get('temperature', 0.0)
            )
            
            # -----------------------------
            # Decode outputs
            # -----------------------------
            generated_text = self.tokenizer.decode(
                generated_tokens,
                skip_special_tokens=False
            )

            result = {
                "prompt": self.tokenizer.decode(prompt_token, add_special_tokens=False),
                "generated_text": generated_text,
                "label_text": (
                    label_token.item()
                    if self.cfg.data.num_bucket else
                    self.tokenizer.decode(label_token, add_special_tokens=False)
                ),
                "previous_text": self.tokenizer.decode(prev_token, add_special_tokens=False),
                "mean_previous_value": mean_prev
            }

            if len(results) < 3:
                print(f"\n--- Sample {len(results)} ---")
                print(f"  prompt (tail): ...{result['prompt'][-300:]}")
                print(f"  generated:     {result['generated_text']}")
                print(f"  label:         {result['label_text']}")
                print(f"  previous:      {result['previous_text']}")

            results.append(result)


        return results

    def run_inference_num_bucket(self, dataset):
        from torch.utils.data import DataLoader

        num_tokens = self.tokenizer.encode(
            " ".join([f"[NUM_{i}]" for i in range(1, self.cfg.data.num_bucket_num + 1)]),
            add_special_tokens=False
        )

        results = []

        loader = DataLoader(
            dataset,
            batch_size=self.cfg.test.batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )

        for batch in tqdm(loader, desc="Running num bucket inference"):
            prompt_tokens, label_token, prev_token, _ = batch
            prompt_tokens = prompt_tokens.to(self.device)

            outputs = self.model(prompt_tokens)
            logits = outputs.logits if hasattr(outputs, 'logits') else outputs

            next_token_logits = logits[:, -1, :]
            probs = F.softmax(next_token_logits, dim=-1)

            for i in range(prompt_tokens.size(0)):
                prob_dict = {
                    self.tokenizer.decode([tid], skip_special_tokens=False): probs[i, tid].item()
                    for tid in num_tokens
                }

                best_token_id = max(num_tokens, key=lambda x: probs[i, x].item())

                result = {
                    "prompt": self.tokenizer.decode(prompt_tokens[i], add_special_tokens=False),
                    "generated_text": self.tokenizer.decode([best_token_id], skip_special_tokens=False),
                    "label_text": label_token[i].item(),
                    "previous_text": self.tokenizer.decode(prev_token[i], add_special_tokens=False),
                    "prob_dict": prob_dict,
                }

                results.append(result)

        return results

    def save_results(self, results, save_path):
        """결과 저장"""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, "wb") as f:
            pickle.dump(results, f)
        print(f"Results saved to {save_path}")

    def predict(self):
        """Run inference, optionally on a shard of the test set.

        Configure via hydra overrides:
          test.shard_idx=N test.num_shards=M
        Each shard saves to results_shardN.json independently.
        Run merge_shards.py after all shards finish to combine into results.json.
        """
        print("Starting local inference...")
        torch.cuda.empty_cache()

        shard_idx  = int(self.cfg.test.get("shard_idx",  0))
        num_shards = int(self.cfg.test.get("num_shards", 1))

        _, _, test_prompt_dataset, _ = make_dataset(self.cfg, self.tokenizer, prompt_test=True)
        total = len(test_prompt_dataset)

        out_dir = self.cfg.data_path

        if num_shards > 1:
            indices = list(range(shard_idx, total, num_shards))
            test_prompt_dataset = Subset(test_prompt_dataset, indices)
            out_path = os.path.join(out_dir, f"results_shard{shard_idx:03d}.json")
            print(f"Shard {shard_idx}/{num_shards}: {len(test_prompt_dataset):,} / {total:,} samples → {out_path}")
        else:
            out_path = os.path.join(out_dir, "results.json")
            print(f"Full dataset: {total:,} samples → {out_path}")

        if self.cfg.data.num_bucket:
            results = self.run_inference_num_bucket(test_prompt_dataset)
        else:
            results = self.run_inference(test_prompt_dataset)

        with open(out_path, "w") as f:
            json.dump(results, f, indent=2, cls=CustomEncoder)
        print(f"Saved → {out_path}")

        post_processor = PostProcessor(self.cfg, self.tokenizer)
        save_path = post_processor.post_process(
            results,
            self.cfg.data_name + "_" + self.cfg.data_path.split('/')[-2]
        )

        return save_path