"""
Quantization and Export Script for Recurrent Video-SLM.
Merges fine-tuned LoRA weights directly into the base Qwen2.5-3B model,
applies PyTorch CPU INT8 dynamic quantization to the attention/MLP layers,
and exports a standalone lightweight model (~3 GB) for local edge inference.
"""

import os
import sys

# Use local cached files only, no network checks
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import time
import torch
import torch.ao.quantization as quantization

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.models.video_slm import RecurrentVideoSLM


def main():
    checkpoint_path = os.path.join(PROJECT_ROOT, "recurrent_vlm_final_weights.pt")
    output_dir = os.path.join(PROJECT_ROOT, "cctv_slm_quantized")
    os.makedirs(output_dir, exist_ok=True)
    output_pt = os.path.join(output_dir, "recurrent_vlm_quantized.pt")

    print(f"=== Step 1: Loading Base Recurrent Video-SLM on CPU ===")
    t0 = time.time()
    model = RecurrentVideoSLM(
        slm_model_name="Qwen/Qwen2.5-3B-Instruct",
        vision_model_name="google/siglip-so400m-patch14-384",
        num_slots=64,
        load_in_4bit=False,
        device=torch.device("cpu")
    )
    print(f"Base model loaded in {time.time() - t0:.1f}s")

    print(f"\n=== Step 2: Injecting Fine-Tuned Weights from {checkpoint_path} ===")
    t0 = time.time()
    model.load_pretrained_weights(checkpoint_path, device="cpu")
    print(f"Weights injected in {time.time() - t0:.1f}s")

    print(f"\n=== Step 3: Merging LoRA Adapters into Base SLM ===")
    t0 = time.time()
    if hasattr(model.slm, "merge_and_unload"):
        model.slm = model.slm.merge_and_unload()
        print(f"LoRA adapters merged permanently in {time.time() - t0:.1f}s")
    else:
        print("Model already merged or not a PeftModel.")

    print(f"\n=== Step 4: Applying INT8 Dynamic Quantization to SLM Linear Layers ===")
    t0 = time.time()
    model.slm = quantization.quantize_dynamic(
        model.slm,
        {torch.nn.Linear},
        dtype=torch.qint8
    )
    print(f"INT8 Quantization completed in {time.time() - t0:.1f}s")

    print(f"\n=== Step 5: Repacking QLinear Biases and Standard Parameters to Float32 ===")
    from torch.ao.nn.quantized.dynamic.modules.linear import Linear as QLinear
    model.compute_dtype = torch.float32

    if hasattr(model, "vision_encoder"):
        model.vision_encoder = model.vision_encoder.float()
    if hasattr(model, "memory_cell"):
        model.memory_cell = model.memory_cell.float()

    qlinear_count = 0
    param_count = 0
    for name, module in model.slm.named_modules():
        if isinstance(module, QLinear):
            w, b = module._weight_bias()
            if b is not None and b.dtype != torch.float32:
                module.set_weight_bias(w, b.float())
                qlinear_count += 1
        else:
            for p in module.parameters(recurse=False):
                if p.is_floating_point() and p.dtype != torch.float32:
                    p.data = p.data.float()
                    param_count += 1
            for buf in module.buffers(recurse=False):
                if buf.is_floating_point() and buf.dtype != torch.float32:
                    buf.data = buf.data.float()

    print(f"Repacked {qlinear_count} QLinear biases and {param_count} parameters to Float32 for robust CPU execution.")

    print(f"\n=== Step 6: Testing Verification Inference ===")
    dummy_video = torch.zeros(1, 4, 3, 384, 384, dtype=torch.float32)
    dummy_timestamps = torch.linspace(0.0, 1.0, 4).unsqueeze(0)
    prompt = "<|im_start|>system\nAnswer the surveillance question concisely.<|im_end|>\n<|im_start|>user\nQuestion: What do you see?\nAnswer:<|im_end|>\n<|im_start|>assistant\n"
    
    t0 = time.time()
    print("Generating test tokens...")
    try:
        test_out = model.generate(
            video=dummy_video,
            timestamps=dummy_timestamps,
            prompt=prompt,
            max_new_tokens=16,
            do_sample=False
        )
        print(f"Test generation succeeded in {time.time() - t0:.1f}s! Output:\n'{test_out}'")
    except Exception as e:
        print(f"Warning during test generation: {e}")

    print(f"\n=== Step 7: Saving Quantized Model to {output_pt} ===")
    t0 = time.time()
    # Save the complete self-contained quantized model
    torch.save(model, output_pt)
    file_size_gb = os.path.getsize(output_pt) / (1024 ** 3)
    print(f"Successfully exported standalone quantized model to '{output_pt}' ({file_size_gb:.2f} GB) in {time.time() - t0:.1f}s!")

    # Save tokenizer config into the directory as well
    tokenizer_dir = os.path.join(output_dir, "tokenizer")
    model.tokenizer.save_pretrained(tokenizer_dir)
    print(f"Tokenizer saved to {tokenizer_dir}")


if __name__ == "__main__":
    main()
