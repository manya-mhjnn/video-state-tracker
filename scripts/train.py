import os
import argparse
import yaml
import torch
from torch.utils.data import DataLoader, Subset

from src.models.video_slm import RecurrentVideoSLM
from src.data.dataset import SurveillanceVideoQADataset
from src.data.collator import VideoQACollator
from src.training.trainer import Trainer


def parse_args():
    parser = argparse.ArgumentParser(description="Train Recurrent Video-SLM")
    parser.add_argument("--config", type=str, default="configs/train_config.yaml", help="Path to training config")
    parser.add_argument("--model_config", type=str, default="configs/model_config.yaml", help="Path to model config")
    return parser.parse_args()


def main():
    args = parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    with open(args.model_config, "r") as f:
        model_cfg = yaml.safe_load(f)

    data_cfg = cfg["data"]
    train_cfg = cfg["training"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. Build Model
    print("Initializing Recurrent Video-SLM...")
    model = RecurrentVideoSLM(
        slm_model_name=model_cfg["model"]["slm_model_name"],
        vision_model_name=model_cfg["model"]["vision_model_name"],
        num_slots=model_cfg["model"]["num_slots"],
        ortho_loss_weight=model_cfg["model"]["ortho_loss_weight"],
        load_in_4bit=model_cfg["model"]["load_in_4bit"],
        lora_r=model_cfg["lora"]["r"],
        lora_alpha=model_cfg["lora"]["lora_alpha"],
        lora_dropout=model_cfg["lora"]["lora_dropout"],
        lora_target_modules=model_cfg["lora"]["target_modules"],
        device=device
    )

    # Enable gradient checkpointing for memory safety
    if hasattr(model.slm, "gradient_checkpointing_enable"):
        model.slm.gradient_checkpointing_enable()
    if hasattr(model.slm, "enable_input_require_grads"):
        model.slm.enable_input_require_grads()

    # 2. Build Dataset
    print(f"Loading dataset from: {data_cfg['annotations_path']}")
    dataset = SurveillanceVideoQADataset(
        videos_dir=data_cfg["videos_dir"],
        annotations_path=data_cfg["annotations_path"],
        num_frames=data_cfg.get("num_frames", 8),
        image_size=data_cfg.get("image_size", 384),
        cache_dir=data_cfg.get("cache_dir", None),
        training=True
    )

    num_samples = data_cfg.get("num_train_samples")
    if num_samples and num_samples > 0:
        subset_len = min(num_samples, len(dataset))
        dataset = Subset(dataset, range(subset_len))
        print(f"Subsampled dataset to {len(dataset)} samples.")
    else:
        print(f"Full dataset size: {len(dataset)} samples.")

    collator = VideoQACollator(tokenizer=model.tokenizer)
    train_loader = DataLoader(
        dataset,
        batch_size=train_cfg["micro_batch_size"],
        shuffle=True,
        drop_last=True,
        collate_fn=collator,
        num_workers=train_cfg.get("num_workers", 2),
        pin_memory=train_cfg.get("pin_memory", True) if torch.cuda.is_available() else False,
        persistent_workers=train_cfg.get("persistent_workers", False),
        prefetch_factor=train_cfg.get("prefetch_factor", 2)
    )

    # 3. Trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        lr_vision_memory=float(train_cfg["lr_vision_memory"]),
        lr_slm_lora=float(train_cfg["lr_slm_lora"]),
        weight_decay=float(train_cfg["weight_decay"]),
        warmup_ratio=float(train_cfg["warmup_ratio"]),
        grad_accum_steps=train_cfg["grad_accum_steps"],
        max_grad_norm=float(train_cfg["max_grad_norm"]),
        max_text_len=data_cfg.get("max_text_len", 96),
        epochs=train_cfg["epochs"],
        save_dir=train_cfg["save_dir"],
        log_interval=train_cfg.get("log_interval", 10),
        device=device
    )

    trainer.train()


if __name__ == "__main__":
    main()
