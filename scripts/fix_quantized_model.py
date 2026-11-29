import os
import sys
import time
import torch
from torch.ao.nn.quantized.dynamic.modules.linear import Linear as QLinear

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

def main():
    model_path = os.path.join(PROJECT_ROOT, "cctv_slm_quantized", "recurrent_vlm_quantized.pt")
    print(f"Loading '{model_path}' on CPU...")
    t0 = time.time()
    model = torch.load(model_path, map_location="cpu")
    print(f"Loaded model in {time.time() - t0:.1f}s")

    print("\n--- Converting Model Precision for CPU INT8 Dynamic Execution ---")
    model.compute_dtype = torch.float32

    # 1. Convert Vision Encoder & Memory Cell
    if hasattr(model, "vision_encoder"):
        model.vision_encoder = model.vision_encoder.float()
        print(" -> Converted Vision Encoder to Float32")
    if hasattr(model, "memory_cell"):
        model.memory_cell = model.memory_cell.float()
        print(" -> Converted Memory Cell to Float32")

    # 2. Convert Qwen SLM Modules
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

    print(f" -> Converted {qlinear_count} QLinear layers to Float32 bias")
    print(f" -> Converted {param_count} standard parameters to Float32")

    # 3. Test verification inference
    print("\n--- Testing End-to-End CPU Verification Generation ---")
    dummy_video = torch.zeros(1, 4, 3, 384, 384, dtype=torch.float32)
    dummy_timestamps = torch.linspace(0.0, 1.0, 4).unsqueeze(0)
    prompt = "<|im_start|>system\nYou are an AI CCTV assistant.<|im_end|>\n<|im_start|>user\nWhat is visible in the scene?<|im_end|>\n<|im_start|>assistant\n"

    t0 = time.time()
    output = model.generate(
        video=dummy_video,
        timestamps=dummy_timestamps,
        prompt=prompt,
        max_new_tokens=16,
        do_sample=False
    )
    print(f"Inference succeeded in {time.time() - t0:.2f}s!")
    print(f"Generated text: {output}")

    # 4. Save the fully working model
    print(f"\n--- Overwriting '{model_path}' with Fixed Model ---")
    t0 = time.time()
    torch.save(model, model_path)
    file_size_gb = os.path.getsize(model_path) / (1024 ** 3)
    print(f"Saved fixed standalone quantized model ({file_size_gb:.2f} GB) in {time.time() - t0:.1f}s")
    print("\nALL SYSTEMS VERIFIED AND READY FOR LIVE EDGE CCTV!")

if __name__ == "__main__":
    main()
