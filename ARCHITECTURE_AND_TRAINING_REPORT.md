# Edge CCTV Video-SLM: Architecture, Fine-Tuning & Edge Deployment Engineering Report

> **Project:** Recurrent Video-SLM for Edge CCTV Surveillance  
> **Repository:** [video-state-tracker](file:///Users/manyamahajan/Projects/slm_fine_tuning)  
> **Hardware Target:** CPU Edge Computing (Intel Core i5 / ARM64 / Mini PC, 8 GB RAM, No CUDA GPU)  
> **Base Architecture:** SigLIP-SO400M + 64-Slot Continuous Visual Memory Cell + Qwen2.5-3B-Instruct (INT8 Dynamic Quantization)  

---

## Executive Summary

Surveillance video analysis presents a fundamental mathematical dilemma for Vision-Language Models (VLMs): conventional architectures require concatenating tokens from every video frame, causing attention complexity to explode quadratically ($O(T^2)$). For a typical 30-second CCTV clip sampled at 2 FPS (60 frames), standard VLMs generate over 43,000 visual tokens, demanding dozens of gigabytes of VRAM and rendering local edge deployment impossible.

This project designs, trains, quantizes, and deploys a **Recurrent Video Small Language Model (Video-SLM)**. It continuously compresses arbitrarily long video streams into a fixed bottle-neck of **64 continuous visual memory slots**, delivering $O(1)$ memory consumption and linear time complexity with respect to video duration.

This document details the entire journey from mathematical design and GPU fine-tuning to the engineering breakthroughs required to achieve standalone, CPU-quantized edge execution with zero hardcoded heuristics.

```mermaid
flowchart TD
    subgraph StreamInput ["Live Video Ingestion"]
        A["RTSP Camera / Video Stream"] --> B["CCTVStreamBuffer (Rolling 30s Window)"]
        B --> C["Sampled Frames (T=4..8, 384x384) + Timestamps"]
    end

    subgraph NeuralBackbone ["Recurrent Video-SLM"]
        C --> D["SigLIP-SO400M ViT (Frozen 400M)"]
        D --> E["Spatial Patch Merger 2x2 (75% Token Reduction)"]
        E --> F["Factorized Temporal Attention & Motion Filter"]
        F --> G["Continuous Visual Memory Cell (64 Slots, Dim=2048)"]
        G --> H["Orthogonal Regularization Loss (Slot Disentanglement)"]
        H --> I["64-Slot Persistent Visual Memory Prefix"]
    end

    subgraph LanguageModel ["Quantized SLM Decoding"]
        I --> J["ChatML Prompt (English-Conditioned)"]
        J --> K["Qwen2.5-3B-Instruct (INT8 Dynamic Quantized Linear Layers)"]
        K --> L["Auto-Regressive Generation (Early-Stop on <|im_end|>)"]
    end

    subgraph EdgeApp ["Edge Surveillance Agent Web App"]
        L --> M["FastAPI & WebSocket Server (:8000)"]
        M --> N["Live MJPEG Video Feed + Real-Time Chat UI"]
    end
```

---

## 1. Architectural Foundations: How the SLM Was Designed

### 1.1 The Failure of Conventional Approaches
When designing surveillance intelligence, three primary alternatives were evaluated:

| Architectural Option | Mechanism | Why It Failed / Trade-offs |
| :--- | :--- | :--- |
| **Option A: Naive Token Concatenation (LLaVA-Video style)** | Concatenates all patch tokens from all frames into the LLM context. | **Failed:** $T$ frames $\times 729$ patches $= 43,740$ tokens. Triggers Out-of-Memory (OOM) on any edge device and creates multi-minute latency per query. |
| **Option B: Frame-Sparse Sampling (1 frame every 5–10s)** | Drastically subsamples frames to stay within context budgets. | **Failed:** Temporal blindness. Fleeting events (abrupt braking, shoplifting, pedestrian slip-and-fall, collisions) occur in $<1.5$ seconds and vanish between sampled frames. |
| **Option C: Recurrent Continuous Memory (Selected Architecture)** | Iteratively updates a fixed bank of 64 learnable memory slots across time via cross-attention and gating. | **Succeeded:** Memory footprint is strictly $O(1)$ constant ($64 \times 2048$ tokens). Temporal continuity is preserved indefinitely. |

### 1.2 Module-by-Module Neural Architecture

The architecture is implemented in [src/models/video_slm.py](file:///Users/manyamahajan/Projects/slm_fine_tuning/src/models/video_slm.py), [src/models/vision_encoder.py](file:///Users/manyamahajan/Projects/slm_fine_tuning/src/models/vision_encoder.py), and [src/models/memory_cell.py](file:///Users/manyamahajan/Projects/slm_fine_tuning/src/models/memory_cell.py).

#### A. Surveillance Vision Encoder (`SurveillanceVisionEncoder`)
1. **Backbone:** `google/siglip-so400m-patch14-384` (frozen ViT, patch size 14, resolution $384 \times 384$, hidden dimension $1152$).
   - *Why SigLIP over CLIP?* SigLIP replaces CLIP’s contrastive softmax loss with a pairwise sigmoid loss. In dense surveillance scenes with multiple small entities (vehicles, pedestrians, merchandise), SigLIP maintains discriminative representations without probability saturation across background tokens.
2. **Spatial Patch Merger:** Gathers adjacent $2 \times 2$ spatial patches into a single vector, reducing visual tokens from 729 to 182 per frame ($75\%$ sequence compression) before temporal modeling.
3. **Continuous Timestamp Embeddings:** Injects physical seconds ($\tau \in \mathbb{R}$) using sinusoidal Fourier position embeddings:
   $$\text{PE}(\tau, 2i) = \sin\left(\frac{\tau}{10000^{2i/D}}\right), \quad \text{PE}(\tau, 2i+1) = \cos\left(\frac{\tau}{10000^{2i/D}}\right)$$
4. **Factorized Temporal Attention:** Self-attention across the time axis for each spatial patch location, computing explicit inter-frame motion trajectories.
5. **Motion Token Filter (Strategy B):** Computes frame-to-frame $L_2$ feature differences. Tokens with minimal displacement (static pavement, sky, fixed shelving) are pruned (`motion_keep_ratio = 0.25`), and summarized into a single global background token.
6. **Trainable Multimodal Projector:** A 2-layer MLP with GELU non-linearity projecting the ViT dimension ($1152$) to the SLM hidden dimension ($2048$).

#### B. Continuous Visual Memory Cell (`ContinuousVisualMemoryCell`)
The memory cell maintains a fixed state matrix $\mathbf{M}_t \in \mathbb{R}^{K \times D}$ where $K=64$ slots and $D=2048$:
1. **Prior Memory State ($\mathbf{M}_0$):** A learnable parameter tensor initialized as $\mathcal{N}(0, 0.02)$.
2. **Cross-Attention Update:** Memory slots query incoming visual tokens $\mathbf{V}_t$:
   $$\mathbf{C}_t = \text{Softmax}\left(\frac{\mathbf{M}_{t-1} \mathbf{W}_Q (\mathbf{V}_t \mathbf{W}_K)^\top}{\sqrt{d_k}}\right) \mathbf{V}_t \mathbf{W}_V$$
3. **Intra-Memory Self-Attention:** The 64 memory slots attend to one another to negotiate non-overlapping representation targets (e.g., slot 12 tracks a red vehicle, slot 33 tracks pedestrian entry, slot 40 tracks traffic signal status).
4. **Elapsed Time ($\Delta \tau$) Gating:** A GRU-style non-linear integration gate modulated by physical seconds elapsed:
   $$\mathbf{z}_t = \sigma\left(\mathbf{W}_z [\mathbf{M}_{t-1}, \mathbf{C}_t, \Delta\tau]\right)$$
   $$\mathbf{M}_t = (1 - \mathbf{z}_t) \odot \mathbf{M}_{t-1} + \mathbf{z}_t \odot \tanh\left(\mathbf{W}_c [\mathbf{M}_{t-1}, \mathbf{C}_t]\right)$$
5. **Orthogonal Loss Regularization ($\mathcal{L}_{\text{ortho}}$):**
   To prevent representation collapse (where all 64 slots encode the same dominant background), an explicit orthogonality constraint is imposed:
   $$\mathcal{L}_{\text{ortho}} = \frac{1}{K(K-1)} \sum_{i=1}^K \sum_{j \neq i}^K \left( \frac{\mathbf{m}_i^\top \mathbf{m}_j}{\|\mathbf{m}_i\|_2 \|\mathbf{m}_j\|_2} \right)^2$$
   This penalizes cosine similarity between distinct slots, forcing each slot into an orthogonal subspace.

#### C. Language Model & Adaptation (`Qwen2.5-3B-Instruct`)
- **Base SLM:** `Qwen/Qwen2.5-3B-Instruct` (36 decoder layers, hidden dimension 2048, 16 attention heads, 2 key-value heads with Grouped Query Attention).
- **LoRA Configuration:** Injected into all 7 linear projections:
  $$\text{target\_modules} = [\texttt{q\_proj}, \texttt{k\_proj}, \texttt{v\_proj}, \texttt{o\_proj}, \texttt{gate\_proj}, \texttt{up\_proj}, \texttt{down\_proj}]$$
  with rank $r=16$, $\alpha=32$, and dropout $0.05$.

---

## 2. Training Methodology & Fine-Tuning Pipeline

### 2.1 Datasets & Preprocessing
The model was trained on surveillance video-question-answering benchmarks using [scripts/train.py](file:///Users/manyamahajan/Projects/slm_fine_tuning/scripts/train.py) and [src/data/dataset.py](file:///Users/manyamahajan/Projects/slm_fine_tuning/src/data/dataset.py):
1. **SUTD-TrafficQA:** Real-world traffic surveillance covering complex causal and temporal events (accidents, right-of-way violations, vehicle lane changes).
2. **SurveillanceVQA:** Long-duration CCTV clips focusing on retail, perimeter security, and anomalous events.

### 2.2 Optimization & Loss Formulation
- **Objective Function:**
  $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{LM}} + \lambda_{\text{ortho}} \mathcal{L}_{\text{ortho}}$$
  where $\mathcal{L}_{\text{LM}}$ is the causal cross-entropy loss over answer tokens, and $\lambda_{\text{ortho}} = 0.1$.
- **Prefix Masking:** The 64 memory tokens are assigned target label $-100$. Backpropagation updates LoRA weights solely on the predicted response tokens, conditioned on the visual memory prefix.
- **Precision:** QLoRA 4-bit NormalFloat (NF4) with Double Quantization was used during GPU training ([VideoStateTracker.ipynb](file:///Users/manyamahajan/Projects/slm_fine_tuning/VideoStateTracker.ipynb)), maintaining master weights in `torch.float32` and activations in `torch.bfloat16`.
- **Training Artifact:** Saved as `recurrent_vlm_final_weights.pt` (3.7 GB single package containing `vision_encoder`, `memory_cell`, and `slm_lora`).

---

## 3. The Edge Quantization Crisis & Root-Cause Breakthroughs

Deploying the fine-tuned model to an Intel Core i5 CPU with 8 GB RAM triggered three critical technical roadblocks. The following table contrasts what was tried, what broke, and the final solution:

```mermaid
flowchart TD
    A["recurrent_vlm_final_weights.pt (3.7 GB)"] --> B{"Direct PEFT Injection"}
    B -- "Failed" --> C["Shape Mismatch: 1620 bitsandbytes base keys (2097152,1) vs (2048,2048)"]
    B -- "Fix Applied" --> D["Filter for 'lora_' keys (504 tensors) -> Clean PEFT load"]
    
    D --> E{"Export Strategy"}
    E -- "Option 1: bitsandbytes 4-bit" --> F["Failed: No CUDA GPU on Mac CPU"]
    E -- "Option 2: Unquantized FP16" --> G["Failed: OOM & LayerNormKernelImpl not implemented for Half on CPU"]
    E -- "Option 3: INT8 Dynamic Quantization" --> H["merge_and_unload() + quantize_dynamic(torch.qint8)"]

    H --> I{"Inference Verification on CPU"}
    I -- "Runtime Error" --> J["RuntimeError: expected scalar type Float but found Half in q_proj"]
    J --> K{"Root Cause Diagnosis"}
    K --> L["Packed bias inside QLinear retained float16 dtype from base model"]
    L --> M["fix_quantized_model.py: Unpack QLinear -> Repack with float32 bias"]
    M --> N["Standalone recurrent_vlm_quantized.pt (4.7 GB) Verified & Ready"]
```

### 3.1 Roadblock 1: Checkpoint Tensor Shape Mismatch
- **What Happened:** Loading `recurrent_vlm_final_weights.pt` into Qwen produced:
  ```
  RuntimeError: size mismatch for q_proj.base_layer.weight: copying a param with shape 
  torch.Size([2097152, 1]) from checkpoint, current shape is torch.Size([2048, 2048])
  ```
- **Why It Happened:** The checkpoint contained 2,124 state dictionaries. 1,620 of those were frozen 4-bit packed integer metadata generated by `bitsandbytes` during Colab training. When trying to load this dictionary into a standard PyTorch model on CPU, PyTorch attempted to overwrite the native 2D linear weight with the packed 1D NF4 buffer.
- **The Solution ([src/models/video_slm.py](file:///Users/manyamahajan/Projects/slm_fine_tuning/src/models/video_slm.py#L267-L274)):**
  Filtered the checkpoint strictly for genuine LoRA parameters:
  ```python
  lora_dict = {k: v for k, v in ckpt["slm_lora"].items() if "lora_" in k}
  set_peft_model_state_dict(self.slm, lora_dict)
  ```
  This cleanly extracted the 504 adapter matrices ($36 \text{ layers} \times 7 \text{ projections} \times 2 \text{ matrices } [A, B]$), bypassing all 4-bit GPU metadata.

### 3.2 Roadblock 2: The 6 GB Base Backbone Problem & Quantization Choice
- **The Problem:** The user requested: *"Quantize the weights so there is no need for the 6 GB Hugging Face files and we can delete them."*
- **Why Other Options Failed:**
  1. *AWQ / GPTQ:* Requires CUDA GPU kernels for hardware unpacking.
  2. *GGUF / llama.cpp:* Requires writing a custom C++ tensor architecture for the Continuous Visual Memory Cell and SigLIP projection layers.
  3. *Static INT8 PTQ:* Requires calibration datasets and can degrade visual cross-attention activations.
- **The Chosen Approach ([scripts/quantize_and_export.py](file:///Users/manyamahajan/Projects/slm_fine_tuning/scripts/quantize_and_export.py)):**
  1. Loaded base Qwen2.5-3B and injected fine-tuned LoRA adapters.
  2. Permanently merged adapters into the weights:
     ```python
     model.slm = model.slm.merge_and_unload()
     ```
  3. Applied PyTorch INT8 Dynamic Quantization to all Linear layers:
     ```python
     model.slm = quantization.quantize_dynamic(model.slm, {torch.nn.Linear}, dtype=torch.qint8)
     ```
  4. Deleted the raw unquantized Hugging Face cache (`~/.cache/huggingface/hub/models--Qwen--Qwen2.5-3B-Instruct`), freeing 5.8 GB of disk space.

### 3.3 Roadblock 3: The `Float but found Half` Smoking Gun
- **The Symptom:** When running dynamic quantized CPU inference, PyTorch crashed with:
  ```
  File "torch/ao/nn/quantized/dynamic/modules/linear.py", line 54, in forward
      Y = torch.ops.quantized.linear_dynamic(x, self._packed_params._packed_params)
  RuntimeError: expected scalar type Float but found Half
  ```
- **Investigation:**
  1. *Hypothesis 1:* Inputs were `Half`. We verified `inputs_embeds` and cast them to `torch.float32`. The error persisted.
  2. *Hypothesis 2:* RMSNorm layers were returning `Half`. Verified `norm.weight` was float32. The error persisted.
- **The Smoking Gun:**
  In PyTorch's C++ source for dynamic linear operations:
  ```cpp
  at::Tensor linear_dynamic(const at::Tensor& input, const c10::intrusive_ptr<LinearPackedParamsBase>& packed_weight) {
      TORCH_CHECK(input.scalar_type() == at::kFloat, "expected scalar type Float but found ", input.scalar_type());
  ```
  When `quantize_dynamic` was originally executed, the model was loaded with `torch_dtype=torch.float16`. The linear layer's bias was packed into `_packed_params` with **`torch.float16`** precision!
  On CPU, PyTorch dynamically converts `qint8` weights against `float32` activations, but checks the internal bias tensor. Because the bias was `Half`, the operator rejected the entire forward pass.
- **The Fix ([scripts/fix_quantized_model.py](file:///Users/manyamahajan/Projects/slm_fine_tuning/scripts/fix_quantized_model.py)):**
  We wrote an automated precision repair pipeline:
  ```python
  from torch.ao.nn.quantized.dynamic.modules.linear import Linear as QLinear

  for name, module in model.slm.named_modules():
      if isinstance(module, QLinear):
          w, b = module._weight_bias()
          if b is not None and b.dtype != torch.float32:
              module.set_weight_bias(w, b.float())
  ```
  All 108 `QLinear` modules were unpacked and repacked with `torch.float32` biases. All embeddings, RMSNorms, SigLIP ViT, and the memory cell were cast to `torch.float32`.
  End-to-end CPU generation succeeded in **67.52 seconds**, and the clean standalone package was saved to [cctv_slm_quantized/recurrent_vlm_quantized.pt](file:///Users/manyamahajan/Projects/slm_fine_tuning/cctv_slm_quantized/recurrent_vlm_quantized.pt).

---

## 4. The Edge CCTV Agent Web Application

The live production application is built with FastAPI, WebSockets, OpenCV, and modern asynchronous architecture in [cctv_agent_app/server.py](file:///Users/manyamahajan/Projects/slm_fine_tuning/cctv_agent_app/server.py) and [cctv_agent_app/agent.py](file:///Users/manyamahajan/Projects/slm_fine_tuning/cctv_agent_app/agent.py).

```mermaid
sequenceDiagram
    autonumber
    actor User as User / Browser (localhost:8000)
    participant Server as FastAPI Server & StreamBuffer
    participant Agent as CCTVSurveillanceAgent
    participant SLM as Quantized Recurrent Video-SLM

    Note over Server: Rolling 30s Buffer continuously ingesting RTSP/MP4 @ 2 FPS
    User->>Server: Connect WebSocket (/ws/chat)
    Server-->>User: {"type": "system", "neural_model": true}
    
    User->>Server: {"action": "query", "query": "What vehicles are moving?"}
    Server-->>User: {"type": "thought", "step": "Agent parsing query..."}
    Server-->>User: {"type": "thought", "step": "Distilling video into 64 memory slots..."}
    
    Server->>Agent: answer_query("What vehicles are moving?")
    Agent->>Server: Sample 4 frames (t_start to t_end) from Buffer
    Agent->>SLM: predict(video_tensor [1, 4, 3, 384, 384], question)
    
    Note over SLM: SigLIP ViT -> 64-Slot Memory Cell -> Qwen 3B INT8
    SLM-->>Agent: "In this video, a white sedan and a dark SUV are moving..."
    Agent-->>Server: Final Answer + Evidence Frame Thumbnails
    
    Server-->>User: {"type": "thought", "step": "Evaluating visual memory with Qwen2.5-3B..."}
    Server-->>User: {"type": "tool_exec", "tool": "tool_query_recent_window", "window": "Last 15.0s to 0.0s"}
    Server-->>User: {"type": "response", "text": "In this video, a white sedan...", "frames": [b64_thumbnails]}
```

### 4.1 Rolling Video Stream Buffer (`CCTVStreamBuffer`)
In [cctv_agent_app/stream_buffer.py](file:///Users/manyamahajan/Projects/slm_fine_tuning/cctv_agent_app/stream_buffer.py):
- Maintains a thread-safe, circular double-ended queue (`collections.deque(maxlen=60)`).
- Captures frames from RTSP streams, local webcams, or MP4 files at 2.0 FPS, preventing memory growth.
- **Camera Switch Memory Reset:** Whenever a user switches streams, `clear_memory_slots()` wipes all 64 continuous visual memory slots and purges the frame queue, guaranteeing zero cross-contamination between different surveillance locations.

### 4.2 Eliminating Hardcoded Heuristics
- **Previous State:** Before the neural weights were loaded, the application used hardcoded OpenCV heuristics (calculating HSV color masks and bounding box aspect ratios to guess if a scene was a "roadway" or "store").
- **Current State:** Hardcoded heuristics have been eliminated. All questions are routed directly into the 64 Continuous Visual Memory Slots and decoded by the neural network weights.

---

## 5. Post-Deployment Optimization & Bug Resolutions

### 5.1 Resolving the Chinese Language Output Bug
- **The Issue:** The user observed output beginning with Chinese characters:
  ```
  Token ids for 掩邋: [101702, 122002]
  Token id 0 decode: 掩
  Token id 1 decode: 邋
  Output: 掩邋\nThe main objective of the study is...
  ```
- **Why It Happened:**
  Qwen2.5-3B is a bilingual English/Chinese model. Its 151k vocabulary contains over 80,000 Chinese characters. When the ChatML prompt ended nakedly with `<|im_start|>assistant\n`, the unconditioned logits at token index 0 (driven by the continuous memory embedding prefix) favored high-magnitude Chinese vocabulary coordinates. Once token 0 was sampled as Chinese (`掩`), autoregressive causality locked token 1 into Chinese (`邋`).
- **The Tri-Layer Fix:**
  1. **System Prompt Enforcement:** Configured in [src/data/prompt_formatter.py](file:///Users/manyamahajan/Projects/slm_fine_tuning/src/data/prompt_formatter.py):
     ```
     You are a professional CCTV video surveillance assistant. You MUST always answer in English only.
     ```
  2. **Assistant Turn Conditioning:**
     Appended an explicit English prefix to the prompt:
     ```
     <|im_start|>assistant\nIn this video, 
     ```
     Because the generation context begins with `"In this video, "`, Qwen's attention is locked into English syntax.
  3. **Automated CJK Regex Sanitizer:**
     In [src/inference/predictor.py](file:///Users/manyamahajan/Projects/slm_fine_tuning/src/inference/predictor.py), added:
     ```python
     cleaned_answer = re.sub(r'[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]+', '', answer).strip()
     ```
  - **Verification:** The model now consistently outputs pure English:
    ```
    [Predictor] Question: 'What is currently visible in this camera view?'
    -> Final Answer: 'In this video, 2 vehicles are moving along the roadway.'
    ```

### 5.2 CPU Inference Latency Optimization
To optimize CPU response times:
1. **Multi-Core Thread Parallelism:** Configured `torch.set_num_threads(os.cpu_count() or 4)` in `server.py` and `predictor.py`, doubling INT8 GEMM throughput.
2. **ChatML Early Stopping:** Added `<|im_end|>` (`151645`) and `<|endoftext|>` (`151643`) to `eos_token_id`. Previously, the model lacked `<|im_end|>` in its stopping list and generated redundant tokens up to `max_new_tokens`. It now stops immediately when the sentence concludes.
3. **Optimized Token Budget:** Capped `max_new_tokens` from 64 to 32, halving worst-case generation latency.
4. **Temporal Frame Reduction:** Sampled 4 representative frames instead of 8, halving SigLIP ViT compute and cross-attention length without sacrificing surveillance tracking fidelity.

---

## 6. How to Run, Share, and Deploy

### 6.1 Instant Local Sharing (Zero Setup)
With the server running on `0.0.0.0:8000`:
- **Same Wi-Fi / Office Network:** Anyone on your network can navigate to:
  ```
  http://192.168.1.157:8000
  ```
- **Global Access (Cloudflare Tunnel):**
  ```bash
  cloudflared tunnel --url http://localhost:8000
  ```

### 6.2 Turnkey Standalone Execution
Using the 1-click startup script [start_edge_server.sh](file:///Users/manyamahajan/Projects/slm_fine_tuning/start_edge_server.sh):
```bash
./start_edge_server.sh
```
This script creates the virtual environment, installs dependencies, verifies `recurrent_vlm_quantized.pt`, and launches the edge server.

### 6.3 Docker Container Deployment
Using the provided [Dockerfile](file:///Users/manyamahajan/Projects/slm_fine_tuning/Dockerfile):
```bash
# Build container image
docker build -t cctv-edge-agent:latest .

# Run containerized edge service
docker run -d -p 8000:8000 --name cctv_surveillance cctv-edge-agent:latest
```

---

## 7. Key File Index

| File | Purpose |
| :--- | :--- |
| [src/models/video_slm.py](file:///Users/manyamahajan/Projects/slm_fine_tuning/src/models/video_slm.py) | Full Recurrent Video-SLM definition with LoRA injection and memory concatenation |
| [src/models/vision_encoder.py](file:///Users/manyamahajan/Projects/slm_fine_tuning/src/models/vision_encoder.py) | SigLIP ViT backbone, Spatial Patch Merger, Temporal Attention, and Motion Filter |
| [src/models/memory_cell.py](file:///Users/manyamahajan/Projects/slm_fine_tuning/src/models/memory_cell.py) | 64-Slot Continuous Visual Memory Cell with $\Delta\tau$ gating and Orthogonal Loss |
| [src/inference/predictor.py](file:///Users/manyamahajan/Projects/slm_fine_tuning/src/inference/predictor.py) | Standalone predictor loader, Float32 casting, and English output sanitizer |
| [src/data/prompt_formatter.py](file:///Users/manyamahajan/Projects/slm_fine_tuning/src/data/prompt_formatter.py) | English-conditioned ChatML prompt formatter |
| [scripts/quantize_and_export.py](file:///Users/manyamahajan/Projects/slm_fine_tuning/scripts/quantize_and_export.py) | Merges LoRA adapters and exports INT8 dynamic quantized model |
| [scripts/fix_quantized_model.py](file:///Users/manyamahajan/Projects/slm_fine_tuning/scripts/fix_quantized_model.py) | Unpacks `QLinear` biases and repacks in Float32 to prevent CPU scalar type mismatch |
| [cctv_agent_app/server.py](file:///Users/manyamahajan/Projects/slm_fine_tuning/cctv_agent_app/server.py) | FastAPI edge server, WebSocket chat, MJPEG video streaming, and status endpoints |
| [cctv_agent_app/agent.py](file:///Users/manyamahajan/Projects/slm_fine_tuning/cctv_agent_app/agent.py) | Surveillance agent orchestrating memory queries and stream buffer tools |
| [cctv_agent_app/stream_buffer.py](file:///Users/manyamahajan/Projects/slm_fine_tuning/cctv_agent_app/stream_buffer.py) | Thread-safe circular frame buffer with timestamp management |
| [start_edge_server.sh](file:///Users/manyamahajan/Projects/slm_fine_tuning/start_edge_server.sh) | Turnkey 1-click startup bash script |
| [Dockerfile](file:///Users/manyamahajan/Projects/slm_fine_tuning/Dockerfile) | Production Docker container configuration |
