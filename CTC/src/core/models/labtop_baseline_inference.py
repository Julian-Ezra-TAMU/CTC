import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

import json

DEVICE = "cuda"


def run_inference(model, tokenizer, dataloader, output_path, code_to_unit=None):
    model.eval()

    if hasattr(model, "ts_inject_gate"):
        gate_val = torch.tanh(model.ts_inject_gate).item()
        print(f"ts_inject_gate (raw): {model.ts_inject_gate.item():.4f}  tanh: {gate_val:.4f}")

    results = []
    batch_idx = 0

    with torch.no_grad():
        for batch in tqdm(dataloader):
            batch = {
                k: v.to(DEVICE) if isinstance(v, torch.Tensor) else v
                for k, v in batch.items()
            }

            input_ids = batch["input_ids"]
            attention_mask = batch["attention_mask"]

            # Trim trailing pads — prompts are right-padded for batching but
            # generation must start from the actual last real token, not a PAD.
            actual_len = int(attention_mask.sum(dim=1).max().item())
            input_ids = input_ids[:, :actual_len]
            attention_mask = attention_mask[:, :actual_len]

            orig_seq_len = actual_len

            repetition_penalty = 1.3
            max_new_tokens = 50
            generated = input_ids.clone()
            B = input_ids.shape[0]
            done = torch.zeros(B, dtype=torch.bool, device=DEVICE)

            for step in range(max_new_tokens):
                if done.all():
                    break

                attn_mask = torch.ones_like(generated, dtype=torch.long)
                attn_mask[:, :orig_seq_len] = attention_mask

                outputs = model(
                    input_ids=generated,
                    attention_mask=attn_mask,
                    code=batch["code"],
                    time_delta_days=batch["time_delta_days"],
                    static_mask=batch["static_mask"],
                    numeric_value_mask=batch["numeric_value_mask"],
                    numeric_value=batch["numeric_value"],
                    time_values=batch["time_values"],
                    ts_attn_mask=batch["ts_attn_mask"],
                )

                logits = outputs.logits[:, -1, :].clone()
                for b in range(B):
                    unique_ids = generated[b].unique()
                    logits[b, unique_ids] = torch.where(
                        logits[b, unique_ids] > 0,
                        logits[b, unique_ids] / repetition_penalty,
                        logits[b, unique_ids] * repetition_penalty,
                    )
                next_token = logits.argmax(dim=-1, keepdim=True)
                # for finished sequences keep appending EOS so lengths stay equal
                next_token[done] = tokenizer.eos_token_id
                generated = torch.cat([generated, next_token], dim=1)

                done |= (next_token.squeeze(1) == tokenizer.eos_token_id)
                # per-sequence repetition check: last 8 tokens all identical
                if generated.shape[1] >= 8:
                    done |= (generated[:, -8:] == generated[:, -1:]).all(dim=1)

            generated_texts = tokenizer.batch_decode(
                generated[:, input_ids.shape[1]:],
                skip_special_tokens=True,
            )

            if batch_idx % 50 == 0:
                print(f"\n--- batch {batch_idx} samples ---")
                for i in range(min(5, len(generated_texts))):
                    code = int(batch["target_code"][i])
                    unit = code_to_unit.get(code, "") if code_to_unit else ""
                    print(f"  [{i}] generated : {generated_texts[i].strip()!r}  target: {float(batch['target_value'][i])}  unit: {unit}")

            batch_idx += 1

            for i, gen in enumerate(generated_texts):
                results.append({
                    "generated_text": gen.strip(),
                    "target_value": float(batch["target_value"][i]),
                    "target_code": int(batch["target_code"][i]),
                })

    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"Saved {len(results)} results to {output_path}")
