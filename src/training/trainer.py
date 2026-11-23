import os
import time
import math
import logging
from typing import Optional, Dict, Any
import torch
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup

from ..data.prompt_formatter import format_chatml_prompt

logger = logging.getLogger(__name__)


class Trainer:
    """Trainer for Recurrent Video-SLM with differential learning rates and mixed precision."""

    def __init__(
        self,
        model,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        lr_vision_memory: float = 1.5e-4,
        lr_slm_lora: float = 3.0e-5,
        weight_decay: float = 0.01,
        warmup_ratio: float = 0.05,
        grad_accum_steps: int = 2,
        max_grad_norm: float = 1.0,
        max_text_len: int = 96,
        epochs: int = 3,
        save_dir: str = "./checkpoints_recurrent_vlm",
        log_interval: int = 10,
        device: Optional[torch.device] = None,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.grad_accum_steps = grad_accum_steps
        self.max_grad_norm = max_grad_norm
        self.max_text_len = max_text_len
        self.epochs = epochs
        self.save_dir = save_dir
        self.log_interval = log_interval
        self.device = device or model.device

        os.makedirs(self.save_dir, exist_ok=True)

        # 1. Parameter grouping with differential learning rates
        vision_memory_params = [
            p for n, p in model.vision_encoder.named_parameters()
            if p.requires_grad and "vision_model" not in n
        ] + [
            p for p in model.memory_cell.parameters()
            if p.requires_grad
        ]

        slm_lora_params = [
            p for n, p in model.slm.named_parameters()
            if p.requires_grad
        ]

        self.optimizer = torch.optim.AdamW([
            {"params": vision_memory_params, "lr": lr_vision_memory, "weight_decay": weight_decay},
            {"params": slm_lora_params, "lr": lr_slm_lora, "weight_decay": weight_decay}
        ])

        # 2. Scheduler
        total_steps = (len(train_loader) // grad_accum_steps) * epochs
        warmup_steps = max(int(total_steps * warmup_ratio), 5)
        self.scheduler = get_cosine_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=max(total_steps, 1)
        )

        # 3. Scaler
        use_cuda = self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

    def train(self):
        tokenizer = self.model.tokenizer
        global_step = 0
        start_time = time.time()

        print(f"Starting training for {self.epochs} epochs on device: {self.device}")

        for epoch in range(self.epochs):
            self.model.train()
            self.optimizer.zero_grad()
            running_loss = 0.0
            running_lm_loss = 0.0
            running_ortho_loss = 0.0

            print(f"\n{'='*30} Epoch {epoch + 1}/{self.epochs} {'='*30}")

            for step, batch in enumerate(self.train_loader):
                if batch is None:
                    continue

                video = batch["video"].to(self.device, non_blocking=True)
                timestamps = batch["timestamps"].to(self.device, non_blocking=True)

                prompt_list = batch.get("prompts", batch.get("prompt"))
                target_list = batch.get("targets", batch.get("target"))

                # Format prompts & targets
                formatted_prompts = [format_chatml_prompt(p) for p in prompt_list]
                full_texts = [p + t.strip() + tokenizer.eos_token for p, t in zip(formatted_prompts, target_list)]

                tokens = tokenizer(
                    full_texts,
                    padding=True,
                    truncation=True,
                    max_length=self.max_text_len,
                    return_tensors="pt"
                )

                input_ids = tokens["input_ids"].to(self.device)
                attention_mask = tokens["attention_mask"].to(self.device)
                labels = input_ids.clone()

                # Mask prompt & padding tokens with -100
                for i, p in enumerate(formatted_prompts):
                    p_len = len(tokenizer(p, add_special_tokens=False)["input_ids"])
                    labels[i, :p_len] = -100
                labels[input_ids == tokenizer.pad_token_id] = -100

                if (labels != -100).sum().item() == 0:
                    self.optimizer.zero_grad()
                    continue

                # Forward pass with mixed precision
                autocast_device = "cuda" if self.device.type == "cuda" else "cpu"
                with torch.amp.autocast(autocast_device, dtype=self.model.compute_dtype, enabled=self.device.type == "cuda"):
                    outputs = self.model(
                        video=video,
                        timestamps=timestamps,
                        input_ids=input_ids,
                        labels=labels,
                        attention_mask=attention_mask
                    )
                    loss = outputs["loss"] / self.grad_accum_steps
                    lm_loss = outputs["lm_loss"]
                    ortho_loss = outputs["ortho_loss"]

                if torch.isnan(loss) or torch.isinf(loss):
                    print(f"Warning: NaN/Inf detected at step {step}. Skipping batch.")
                    self.optimizer.zero_grad()
                    continue

                self.scaler.scale(loss).backward()

                running_loss += loss.item() * self.grad_accum_steps
                running_lm_loss += lm_loss.item()
                running_ortho_loss += ortho_loss.item()

                if (step + 1) % self.grad_accum_steps == 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in self.model.parameters() if p.requires_grad],
                        max_norm=self.max_grad_norm
                    )
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.scheduler.step()
                    self.optimizer.zero_grad()
                    global_step += 1

                    if global_step % self.log_interval == 0:
                        avg_loss = running_loss / (step + 1)
                        cur_lr = self.optimizer.param_groups[1]["lr"]
                        elapsed = (time.time() - start_time) / 60
                        print(
                            f"Step [{global_step:4d}] | Epoch {epoch+1} | "
                            f"Loss: {loss.item() * self.grad_accum_steps:.4f} (Avg: {avg_loss:.4f}) | "
                            f"LM Loss: {lm_loss.item():.4f} | Ortho Loss: {ortho_loss.item():.4f} | "
                            f"LR: {cur_lr:.2e} | Time: {elapsed:.1f}m"
                        )

            # Save checkpoint after each epoch
            epoch_save_path = os.path.join(self.save_dir, f"checkpoint_epoch_{epoch + 1}")
            self.model.save_pretrained(epoch_save_path)
            print(f"Saved Epoch {epoch + 1} Checkpoint to: {epoch_save_path}")

        print("\nTraining completed successfully!")
