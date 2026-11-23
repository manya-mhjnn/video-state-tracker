# Surveillance Video State Tracker & SLM Fine-Tuning

A modular, production-ready framework for fine-tuning Small Language Models (SLMs) on video question-answering and surveillance state tracking.

Combines:
- **Vision Backbone**: Frozen high-resolution `google/siglip-so400m-patch14-384` with $2\times 2$ spatial patch merging ($196$ tokens/frame).
- **Temporal Dynamics**: Continuous Fourier timestamp injection, factorized temporal self-attention, and Strategy B dynamic patch filtering.
- **Recurrent Visual Memory Cell**: Distills arbitrary video frame sequences into **64 persistent memory tokens** with elapsed time ($\Delta\tau$) gating and intra-slot self-attention.
- **Language Model**: `Qwen/Qwen2.5-3B-Instruct` with 4-bit QLoRA and virtual memory prefix conditioning.

---

## Repository Structure

```text
slm_fine_tuning/
├── configs/
│   ├── model_config.yaml         # Vision backbone, SLM names, LoRA targets, slot counts
│   └── train_config.yaml         # Dataset paths, batch size, learning rates, epochs
├── src/
│   ├── models/
│   │   ├── patch_merger.py       # 2x2 SpatialPatchMerger
│   │   ├── temporal_modules.py   # ContinuousTimestampEmbedding, TemporalAttention, MotionTokenFilter
│   │   ├── vision_encoder.py     # SurveillanceVisionEncoder wrapper
│   │   ├── memory_cell.py        # ContinuousVisualMemoryCell (64 persistent slots)
│   │   └── video_slm.py          # RecurrentVideoSLM (Vision + Memory + Qwen LoRA)
│   ├── data/
│   │   ├── dataset.py            # SurveillanceVideoQADataset (SUTD-TrafficQA & SurveillanceVQA)
│   │   ├── collator.py           # VideoQACollator with dynamic token padding
│   │   └── prompt_formatter.py   # ChatML prompt formatting
│   ├── training/
│   │   └── trainer.py            # Mixed-precision Trainer with GradScaler & checkpointing
│   └── inference/
│       └── predictor.py          # VideoSLMPredictor for direct inference on videos
├── scripts/
│   ├── train.py                  # Training CLI entrypoint
│   ├── eval.py                   # Evaluation CLI entrypoint
│   └── demo_inference.py         # Single-video testing script
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Installation

```bash
# Clone the repository
git clone <repo-url>
cd slm_fine_tuning

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

---

## Data Preparation

Place your surveillance videos and annotations under `./data`:
```text
data/
├── train.jsonl                   # Annotations in SUTD-TrafficQA or SurveillanceVQA format
└── videos/
    ├── video_001.mp4
    ├── video_002.mp4
    └── ...
```

Edit paths and parameters in [configs/train_config.yaml](file:///Users/manyamahajan/Projects/slm_fine_tuning/configs/train_config.yaml).

---

## Training

Launch fine-tuning with:
```bash
python scripts/train.py --config configs/train_config.yaml --model_config configs/model_config.yaml
```

Checkpoints will be saved automatically to `./checkpoints_recurrent_vlm/checkpoint_epoch_<N>`. Each checkpoint contains:
- `slm_lora/adapter_model.safetensors` (~70 MB)
- `recurrent_vision_memory.pt` (~10 MB, Projector + Memory Cell)
- `tokenizer/` configuration

---

## Evaluation

Evaluate on unseen test samples:
```bash
python scripts/eval.py \
    --checkpoint checkpoints_recurrent_vlm/checkpoint_epoch_3 \
    --num_eval_samples 100 \
    --start_idx 500
```

---

## Single Video Inference

Ask questions on any `.mp4` file:
```bash
python scripts/demo_inference.py \
    --video ./data/videos/sample.mp4 \
    --question "Did any vehicle turn right?" \
    --checkpoint checkpoints_recurrent_vlm/checkpoint_epoch_3
```
