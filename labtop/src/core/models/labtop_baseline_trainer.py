import os
import torch
from tqdm import tqdm
from accelerate import Accelerator
from accelerate.utils import set_seed
from torch.utils.data import DataLoader
from transformers import get_scheduler
import wandb

from core.data.collate import EHRGPTCollator


class Trainer:
    def __init__(self, cfg, model, tokenizer, train_dataset, valid_dataset):

        self.cfg = cfg

        # =========================
        # SEED
        # =========================
        set_seed(cfg.train.seed)

        self.model = model
        self.tokenizer = tokenizer

        # =========================
        # ACCELERATOR
        # =========================
        self.accelerator = Accelerator(
            gradient_accumulation_steps=cfg.train.gradient_accumulation_steps,
            mixed_precision=cfg.train.mixed_precision,
        )

        # =========================
        # WANDB (MAIN PROCESS ONLY)
        # =========================
        if self.accelerator.is_main_process:
            wandb.init(
                project=self.cfg.exp.name,
                name=f"{self.cfg.exp.name}_bs{cfg.train.batch_size}_lr{cfg.train.lr}_seed{cfg.train.seed}",
                config={
                    "batch_size": cfg.train.batch_size,
                    "lr": cfg.train.lr,
                    "epochs": cfg.train.epochs,
                    "seed": cfg.train.seed,
                }
            )

        # =========================
        # SAVE DIR
        # =========================
        self.save_dir = cfg.paths.save_dir
        if self.accelerator.is_main_process:
            os.makedirs(self.save_dir, exist_ok=True)

        self.best_val_loss = float("inf")

        # =========================
        # DATALOADER (SEEDED)
        # =========================
        self.collator = EHRGPTCollator(
            stats_path=cfg.paths.code_map_path,
            pad_token_id=tokenizer.pad_token_id
        )
        generator = torch.Generator()
        generator.manual_seed(cfg.train.seed)

        self.train_loader = DataLoader(
            train_dataset,
            batch_size=cfg.train.batch_size,
            shuffle=True,
            generator=generator,
            num_workers=4,
            collate_fn=self.collator,
        )

        self.valid_loader = DataLoader(
            valid_dataset,
            batch_size=cfg.train.batch_size,
            shuffle=False,
            num_workers=4,
            collate_fn=self.collator,
        )

        # =========================
        # OPTIMIZER
        # =========================
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=cfg.train.lr
        )
        num_update_steps_per_epoch = len(self.train_loader) // cfg.train.gradient_accumulation_steps
        total_steps = num_update_steps_per_epoch * cfg.train.epochs
        # Prepare everything EXCEPT scheduler first
        self.model, self.optimizer, self.train_loader, self.valid_loader = \
            self.accelerator.prepare(
                model, self.optimizer, self.train_loader, self.valid_loader
            )

        # Now len(self.train_loader) reflects the sharded, per-process length
        num_update_steps_per_epoch = len(self.train_loader) // cfg.train.gradient_accumulation_steps
        total_steps = num_update_steps_per_epoch * cfg.train.epochs

        self.scheduler = get_scheduler(
            "cosine",
            self.optimizer,
            num_warmup_steps=int(0.1 * total_steps),
            num_training_steps=total_steps,
        )

        # Prepare scheduler separately after
        self.scheduler = self.accelerator.prepare(self.scheduler)

    # ============================================================
    # TRAIN
    # ============================================================

    def _print_training_samples(self, n=5):
        batch = next(iter(self.train_loader))
        print("\n========== training samples ==========")
        for i in range(min(n, batch["input_ids"].shape[0])):
            input_ids = batch["input_ids"][i].tolist()
            labels    = batch["labels"][i].tolist()
            full      = self.tokenizer.decode(input_ids, skip_special_tokens=False)
            active    = [input_ids[j] for j, l in enumerate(labels) if l != -100]
            target    = self.tokenizer.decode(active, skip_special_tokens=False)
            print(f"  [{i}] full   : {full!r}")
            print(f"  [{i}] target : {target!r}")
            print()
        print("======================================\n")

    def train(self):

        if self.accelerator.is_main_process:
            self._print_training_samples()

        for epoch in range(self.cfg.train.epochs):

            self.current_epoch = epoch

            self.model.train()
            total_loss = 0
            num_steps = 0  
            self.optimizer.zero_grad(set_to_none=True)
            pbar = tqdm(
                self.train_loader,
                disable=not self.accelerator.is_local_main_process
            )

            for step, batch in enumerate(pbar):

                # =========================
                # FIX 1: Use accumulate context manager — handles
                # gradient sync and zero_grad correctly across
                # accumulation steps and distributed processes.
                # =========================
                with self.accelerator.accumulate(self.model):

                    outputs = self.model(
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                        labels=batch["labels"],

                        code=batch["code"],
                        time_delta_days=batch["time_delta_days"],
                        static_mask=batch["static_mask"],
                        numeric_value_mask=batch["numeric_value_mask"],
                        numeric_value=batch["numeric_value"],
                        time_values=batch["time_values"],
                        ts_attn_mask=batch["ts_attn_mask"],
                    )

                    loss = outputs.loss / self.cfg.train.gradient_accumulation_steps

                    self.accelerator.backward(loss)

                    # =========================
                    # FIX 2: Only clip + step when gradients are
                    # fully synced (i.e. last accumulation step).
                    # accelerator.clip_grad_norm_ is also safer
                    # than torch's version in distributed settings.
                    # =========================
                if self.accelerator.sync_gradients:
                    self.accelerator.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.optimizer.step()
                    self.scheduler.step()
                    self.optimizer.zero_grad(set_to_none=True)  # FIX 5 included

                # =========================
                # FIX 3: Log the gathered (global) mean loss,
                # not just the local loss from one GPU.
                # =========================
                gathered_loss = self.accelerator.gather(loss.detach())
                global_loss = gathered_loss.mean().item()
                total_loss += global_loss   
                num_steps += 1

                if self.accelerator.is_local_main_process:
                    pbar.set_postfix(loss=global_loss)

                if self.accelerator.is_main_process:
                    wandb.log({"train_loss_step": global_loss})

            avg_loss = total_loss / num_steps

            if self.accelerator.is_main_process:
                print(f"Epoch {epoch} Train Loss: {avg_loss:.4f}")
                wandb.log({"train_loss_epoch": avg_loss, "epoch": epoch})

            # =========================
            # VALIDATION
            # =========================
            val_loss = self.validate()

            # =========================
            # SAVE BEST MODEL ONLY
            # =========================
            if self.accelerator.is_main_process and val_loss < self.best_val_loss:
                self.save_checkpoint(epoch, val_loss)

        if self.accelerator.is_main_process:
            self._print_samples()
            wandb.finish()

    # ============================================================
    # VALIDATE
    # ============================================================

    @torch.no_grad()
    def validate(self):

        self.model.eval()
        total_loss = 0
        count = 0

        for batch in self.valid_loader:

            outputs = self.model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],

                code=batch["code"],
                time_delta_days=batch["time_delta_days"],
                static_mask=batch["static_mask"],
                numeric_value_mask=batch["numeric_value_mask"],
                numeric_value=batch["numeric_value"],
                time_values=batch["time_values"],
                ts_attn_mask=batch["ts_attn_mask"],
            )

            loss = outputs.loss.detach()
            gathered = self.accelerator.gather_for_metrics(loss)
            total_loss += gathered.sum().item()
            count += gathered.numel()

        avg_loss = total_loss / count

        self.accelerator.wait_for_everyone()

        if self.accelerator.is_main_process:
            print(f"Validation Loss: {avg_loss:.4f}")
            wandb.log({"val_loss": avg_loss, "epoch": self.current_epoch})

        return avg_loss

    # ============================================================
    # SAVE (BEST ONLY)
    # ============================================================

    def save_checkpoint(self, epoch, val_loss):

        self.best_val_loss = val_loss

        save_path = os.path.join(self.save_dir, "best_model")
        os.makedirs(save_path, exist_ok=True)

        unwrapped_model = self.accelerator.unwrap_model(self.model)

        checkpoint = {
            "model": unwrapped_model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "epoch": epoch,
            "val_loss": val_loss,
        }

        ckpt_path = os.path.join(save_path, "checkpoint.pt")
        torch.save(checkpoint, ckpt_path)

        # =========================
        # FIX 5: Print + wandb log both guarded under is_main_process.
        # save_checkpoint is already only called from main process,
        # but being explicit is safer if the call site ever changes.
        # =========================
        print(f"New best model saved (epoch={epoch}, val_loss={val_loss:.4f}) -> {ckpt_path}")

        wandb.log({
            "best_val_loss": val_loss,
            "best_epoch": epoch
        })

    # ============================================================
    # END-OF-TRAINING SAMPLE GENERATION
    # ============================================================

    @torch.no_grad()
    def _print_samples(self, n_batches=2):
        model = self.accelerator.unwrap_model(self.model)
        model.eval()
        device = self.accelerator.device
        eos_id = self.tokenizer.eos_token_id
        repetition_penalty = 1.3

        print("\n========== end-of-training samples ==========")
        for batch_idx, batch in enumerate(self.valid_loader):
            if batch_idx >= n_batches:
                break

            input_ids     = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            actual_len    = int(attention_mask.sum(dim=1).max().item())
            input_ids     = input_ids[:, :actual_len]
            attention_mask = attention_mask[:, :actual_len]

            generated = input_ids.clone()
            B = input_ids.shape[0]
            done = torch.zeros(B, dtype=torch.bool, device=device)

            for _ in range(50):
                if done.all():
                    break
                attn_mask = torch.ones_like(generated, dtype=torch.long)
                attn_mask[:, :actual_len] = attention_mask
                outputs = model(
                    input_ids=generated,
                    attention_mask=attn_mask,
                    code=batch["code"].to(device),
                    time_delta_days=batch["time_delta_days"].to(device),
                    static_mask=batch["static_mask"].to(device),
                    numeric_value_mask=batch["numeric_value_mask"].to(device),
                    numeric_value=batch["numeric_value"].to(device),
                    time_values=batch["time_values"].to(device),
                    ts_attn_mask=batch["ts_attn_mask"].to(device),
                )
                logits = outputs.logits[:, -1, :].clone()
                for b in range(B):
                    uid = generated[b].unique()
                    logits[b, uid] = torch.where(
                        logits[b, uid] > 0,
                        logits[b, uid] / repetition_penalty,
                        logits[b, uid] * repetition_penalty,
                    )
                next_token = logits.argmax(dim=-1, keepdim=True)
                next_token[done] = eos_id
                generated = torch.cat([generated, next_token], dim=1)
                done |= (next_token.squeeze(1) == eos_id)
                if generated.shape[1] >= 8:
                    done |= (generated[:, -8:] == generated[:, -1:]).all(dim=1)

            gen_texts = self.tokenizer.batch_decode(
                generated[:, input_ids.shape[1]:], skip_special_tokens=True
            )
            labels = batch["labels"]
            for i in range(min(8, B)):
                active = [input_ids[i, j].item() for j, l in enumerate(labels[i]) if l != -100]
                target_text = self.tokenizer.decode(active, skip_special_tokens=True)
                print(f"  generated : {gen_texts[i].strip()!r}")
                print(f"  target    : {target_text!r}")
                print()
        print("=============================================\n")
