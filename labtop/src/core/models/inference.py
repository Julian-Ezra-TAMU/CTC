import os
import pickle
import torch
import numpy as np
from tqdm import tqdm
from pathlib import Path
import random

from core.utils.helpers import get_tokenizer, make_dataset
from core.utils.post_processor import PostProcessor
from torch.utils.data import Subset
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch.nn.functional as F
from safetensors.torch import load_file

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
        self.tokenizer = get_tokenizer(cfg)
        self.model = self._load_local_model()
        
    def _load_local_model(self):
        """Load local model (HF or custom Accelerate checkpoint)"""
        print(f"Loading model from {self.cfg.test.model_path}")

        # -----------------------------
        # 1. Try HuggingFace (optional)
        # -----------------------------
        try:
            from transformers import AutoModelForCausalLM

            model = AutoModelForCausalLM.from_pretrained(
                self.cfg.test.model_path,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map="auto" if torch.cuda.device_count() > 1 else None,
                trust_remote_code=True
            )

            if torch.cuda.device_count() <= 1:
                model = model.to(self.device)

            print("✅ Loaded HuggingFace model")
            model.eval()
            return model

        except Exception as e:
            print(f"⚠️ Failed HF load: {e}")

        # -----------------------------
        # 2. Load custom LabTOP model
        # -----------------------------
        print("🔄 Loading custom LabTOPModel...")

        from core.models.model import LabTOPModel
        from accelerate import Accelerator

        # IMPORTANT: must match training setup
        accelerator = Accelerator()

        model = LabTOPModel(self.cfg, self.tokenizer)

        # Wrap model (VERY IMPORTANT for accelerate checkpoints)
        model = accelerator.prepare(model)

        # -----------------------------
        # 3. Load checkpoint (CORRECT WAY)
        # -----------------------------
        ckpt_path = self.cfg.test.model_path

        if os.path.exists(ckpt_path):
            print(f"📦 Loading Accelerate checkpoint from: {ckpt_path}")
            accelerator.load_state(ckpt_path)
        else:
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        # -----------------------------
        # 4. Move to device if needed
        # -----------------------------
        if torch.cuda.device_count() <= 1:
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
        """FAST batched inference"""

        from torch.utils.data import DataLoader

        results = []

        loader = DataLoader(
            dataset,
            batch_size=self.cfg.test.batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True,
            collate_fn=collate_fn   # 🔥 THIS FIXES IT
        )

        for batch in tqdm(loader, desc="Running batched inference"):
            prompt_tokens, label_token, prev_token, mean_prev = batch

            prompt_tokens = prompt_tokens.to(self.device)

            outputs = self.generate_batch(
                prompt_tokens,
                max_new_tokens=self.cfg.test.get('max_new_tokens', 50),
                temperature=self.cfg.test.get('temperature', 0.0)
            )

            input_len = prompt_tokens.size(1)
            batch_size = outputs.size(0)

            for i in range(batch_size):
                generated_tokens = outputs[i][input_len:]

                generated_text = self.tokenizer.decode(
                    generated_tokens,
                    skip_special_tokens=False
                )

                result = {
                    "prompt": self.tokenizer.decode(prompt_tokens[i], add_special_tokens=False),
                    "generated_text": generated_text,
                    "label_text": (
                        label_token[i].item()
                        if self.cfg.data.num_bucket else 
                        self.tokenizer.decode(label_token[i], add_special_tokens=False)
                    ),
                    "previous_text": self.tokenizer.decode(prev_token[i], add_special_tokens=False),
                    "mean_previous_value": mean_prev[i]
                }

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
        """예측 실행"""
        print("Starting local inference...")
        torch.cuda.empty_cache()
        
        # 데이터셋 로드
        _, _, test_prompt_dataset, _ = make_dataset(self.cfg, get_tokenizer(self.cfg), prompt_test=True)

        if self.cfg.mode.debugging_mode:
            test_prompt_dataset = Subset(test_prompt_dataset, random.sample(
                range(len(test_prompt_dataset)), self.cfg.test.sample_size
            ))
            print(f"Using {len(test_prompt_dataset)} samples for debugging")

        # 추론 실행
        if self.cfg.data.num_bucket:
            results = self.run_inference_num_bucket(test_prompt_dataset)
        else:
            results = self.run_inference(test_prompt_dataset)
        
        print(f"Generated {len(results)} results")
        
        # 후처리
        post_processor = PostProcessor(self.cfg, self.tokenizer)
        save_path = post_processor.post_process(
            results, 
            self.cfg.data_name + "_" + self.cfg.data_path.split('/')[-2]
        )
        
        return save_path