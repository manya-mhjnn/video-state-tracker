import os
import time
import argparse
import yaml
import torch
from tqdm import tqdm

from src.models.video_slm import RecurrentVideoSLM
from src.data.dataset import SurveillanceVideoQADataset
from src.data.prompt_formatter import format_chatml_prompt


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Recurrent Video-SLM")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint directory")
    parser.add_argument("--config", type=str, default="configs/train_config.yaml", help="Path to training config")
    parser.add_argument("--model_config", type=str, default="configs/model_config.yaml", help="Path to model config")
    parser.add_argument("--num_eval_samples", type=int, default=100, help="Number of samples to evaluate")
    parser.add_argument("--start_idx", type=int, default=500, help="Start index in dataset")
    return parser.parse_args()


def main():
    args = parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    with open(args.model_config, "r") as f:
        model_cfg = yaml.safe_load(f)

    data_cfg = cfg["data"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load Model
    print(f"Loading model and weights from {args.checkpoint}...")
    model = RecurrentVideoSLM(
        slm_model_name=model_cfg["model"]["slm_model_name"],
        vision_model_name=model_cfg["model"]["vision_model_name"],
        num_slots=model_cfg["model"]["num_slots"],
        load_in_4bit=model_cfg["model"]["load_in_4bit"],
        device=device
    )
    model.load_pretrained_weights(args.checkpoint, device=str(device))
    model.eval()

    # 2. Load Dataset
    dataset = SurveillanceVideoQADataset(
        videos_dir=data_cfg["videos_dir"],
        annotations_path=data_cfg["annotations_path"],
        num_frames=data_cfg.get("num_frames", 8),
        image_size=data_cfg.get("image_size", 384),
        training=False
    )

    start_idx = args.start_idx
    end_idx = min(start_idx + args.num_eval_samples, len(dataset))
    eval_indices = list(range(start_idx, end_idx))

    print(f"Evaluating {len(eval_indices)} samples (index {start_idx} to {end_idx})...")

    results = []
    correct_matches = 0
    latencies = []

    for idx in tqdm(eval_indices, desc="Evaluating"):
        sample = dataset[idx]
        video = sample["video"].unsqueeze(0).to(device)
        timestamps = sample["timestamps"].unsqueeze(0).to(device)
        question = sample["prompt"]
        ground_truth = sample["target"].strip()

        t0 = time.time()
        prompt = format_chatml_prompt(question)
        prediction = model.generate(
            video=video,
            timestamps=timestamps,
            prompt=prompt,
            max_new_tokens=32,
            temperature=0.0,
            do_sample=False
        )
        latency_ms = (time.time() - t0) * 1000
        latencies.append(latency_ms)

        is_match = ground_truth.lower() in prediction.lower()
        if is_match:
            correct_matches += 1

        results.append({
            "idx": idx,
            "question": question,
            "ground_truth": ground_truth,
            "prediction": prediction,
            "latency_ms": latency_ms,
            "match": is_match
        })

    accuracy = (correct_matches / len(eval_indices)) * 100 if eval_indices else 0.0
    avg_latency = sum(latencies) / len(latencies) if latencies else 0.0

    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    print(f"Total Evaluated: {len(eval_indices)}")
    print(f"Accuracy:        {accuracy:.2f}% ({correct_matches}/{len(eval_indices)})")
    print(f"Avg Latency:     {avg_latency:.1f} ms (~{1000 / max(avg_latency, 1e-3):.1f} FPS)")
    print("=" * 60)


if __name__ == "__main__":
    main()
