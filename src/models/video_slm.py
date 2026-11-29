import os
from typing import Optional, Dict, Any
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

from .vision_encoder import SurveillanceVisionEncoder
from .memory_cell import ContinuousVisualMemoryCell


class RecurrentVideoSLM(nn.Module):
    """
    End-to-End Surveillance Video-SLM:
    1. Vision Encoder: SigLIP-SO400M-384 with Patch Merger & Strategy B Motion Filtering.
    2. Recurrent Memory: Distills arbitrary-length videos into 64 persistent slots.
    3. Language Model: Qwen2.5-3B-Instruct (4-bit QLoRA) for video question-answering.
    """
    def __init__(
        self,
        slm_model_name: str = "Qwen/Qwen2.5-3B-Instruct",
        vision_model_name: str = "google/siglip-so400m-patch14-384",
        num_slots: int = 64,
        ortho_loss_weight: float = 0.05,
        load_in_4bit: bool = True,
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        lora_target_modules: Optional[list] = None,
        device: Optional[torch.device] = None
    ):
        super().__init__()
        self.num_slots = num_slots
        self.ortho_loss_weight = ortho_loss_weight

        # Hardware & Precision Configuration
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            self.compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            self.compute_dtype = torch.float32

        # 1. Tokenizer & SLM
        self.tokenizer = AutoTokenizer.from_pretrained(slm_model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        bnb_config = None
        if load_in_4bit and torch.cuda.is_available():
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=self.compute_dtype,
                bnb_4bit_use_double_quant=True
            )

        base_slm = AutoModelForCausalLM.from_pretrained(
            slm_model_name,
            quantization_config=bnb_config,
            device_map="auto" if (load_in_4bit and torch.cuda.is_available()) else None,
            torch_dtype=self.compute_dtype
        )
        self.hidden_dim = base_slm.config.hidden_size

        if load_in_4bit and torch.cuda.is_available():
            base_slm = prepare_model_for_kbit_training(base_slm)

        if lora_target_modules is None:
            lora_target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

        peft_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            target_modules=lora_target_modules,
            lora_dropout=lora_dropout,
            bias="none",
            task_type="CAUSAL_LM"
        )
        self.slm = get_peft_model(base_slm, peft_config)

        # 2. Vision Encoder
        self.vision_encoder = SurveillanceVisionEncoder(
            model_name=vision_model_name,
            slm_hidden_dim=self.hidden_dim,
            freeze_backbone=True,
            use_patch_merger=True,
            enable_timestamp_embed=True,
            enable_temporal_attention=True,
            enable_motion_filter=True,
            motion_keep_ratio=0.25
        ).to(self.device).to(self.compute_dtype)

        # 3. Recurrent Memory Cell
        self.memory_cell = ContinuousVisualMemoryCell(
            hidden_dim=self.hidden_dim,
            num_slots=num_slots,
            num_heads=8,
            ffn_expansion=2
        ).to(self.device).to(self.compute_dtype)

    def compute_ortho_loss(self, memory: torch.Tensor) -> torch.Tensor:
        """
        Forces memory slots to remain mathematically orthogonal,
        preventing slot representation collapse.
        """
        B, K, D = memory.shape
        m_norm = F.normalize(memory, p=2, dim=-1)
        sim_matrix = torch.bmm(m_norm, m_norm.transpose(1, 2))

        identity = torch.eye(K, device=memory.device).unsqueeze(0)
        diff = sim_matrix - identity

        ortho_loss = diff.pow(2).sum(dim=(-1, -2)).mean() / (K * (K - 1))
        return ortho_loss

    def encode_video_to_memory(
        self,
        video: torch.Tensor,
        timestamps: torch.Tensor
    ) -> torch.Tensor:
        """Runs Vision Encoder -> Continuous Visual Memory Cell: [B, T, C, H, W] -> [B, 64, D]."""
        video = video.to(self.device, dtype=self.compute_dtype)
        timestamps = timestamps.to(self.device, dtype=torch.float32)

        visual_tokens = self.vision_encoder(video, timestamps=timestamps)
        memory = self.memory_cell(visual_tokens, timestamps)
        return memory

    def forward(
        self,
        video: torch.Tensor,
        timestamps: torch.Tensor,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None
    ) -> Dict[str, Any]:
        B = video.shape[0]
        input_ids = input_ids.to(self.device)

        memory = self.encode_video_to_memory(video, timestamps)
        text_embeds = self.slm.get_input_embeddings()(input_ids)
        memory = memory.to(text_embeds.dtype)

        combined_embeds = torch.cat([memory, text_embeds], dim=1)

        mem_mask = torch.ones((B, self.num_slots), device=self.device, dtype=torch.long)
        if attention_mask is not None:
            text_mask = attention_mask.to(self.device)
        else:
            text_mask = (input_ids != self.tokenizer.pad_token_id).long()
        combined_mask = torch.cat([mem_mask, text_mask], dim=1)

        if labels is not None:
            labels = labels.to(self.device)
            # Mask out the memory slots with -100 so loss is NOT calculated on visual prefix
            mem_labels = torch.full((B, self.num_slots), -100, device=self.device, dtype=labels.dtype)
            combined_labels = torch.cat([mem_labels, labels], dim=1)

            outputs = self.slm(
                inputs_embeds=combined_embeds,
                attention_mask=combined_mask,
                labels=combined_labels
            )
            lm_loss = outputs.loss
            ortho_loss = self.compute_ortho_loss(memory)
            total_loss = lm_loss + (self.ortho_loss_weight * ortho_loss)

            return {
                "loss": total_loss,
                "lm_loss": lm_loss,
                "ortho_loss": ortho_loss,
                "logits": outputs.logits
            }
        else:
            outputs = self.slm(
                inputs_embeds=combined_embeds,
                attention_mask=combined_mask
            )
            return {"logits": outputs.logits}

    @torch.no_grad()
    def generate(
        self,
        video: torch.Tensor,
        timestamps: torch.Tensor,
        prompt: str,
        max_new_tokens: int = 128,
        temperature: float = 0.2,
        do_sample: bool = False
    ) -> str:
        self.eval()

        if video.dim() == 4:
            video = video.unsqueeze(0)
        if timestamps.dim() == 1:
            timestamps = timestamps.unsqueeze(0)

        memory = self.encode_video_to_memory(video, timestamps)

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        text_embeds = self.slm.get_input_embeddings()(inputs.input_ids)
        if self.device.type == "cpu":
            inputs_embeds = torch.cat([memory.float(), text_embeds.float()], dim=1)
        else:
            inputs_embeds = torch.cat([memory.to(text_embeds.dtype), text_embeds], dim=1)

        mem_mask = torch.ones((1, self.num_slots), device=self.device, dtype=torch.long)
        attention_mask = torch.cat([mem_mask, inputs.attention_mask], dim=1)

        eos_ids = [self.tokenizer.eos_token_id, 151645, 151643]
        eos_ids = list(set([t for t in eos_ids if t is not None]))

        output_ids = self.slm.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            temperature=temperature if do_sample else 1.0,
            do_sample=do_sample,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=eos_ids,
            repetition_penalty=1.15,
            no_repeat_ngram_size=3,
            use_cache=True
        )

        return self.tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()

    def save_pretrained(self, save_directory: str):
        """Saves LoRA adapters, custom vision & memory weights, and tokenizer config."""
        os.makedirs(save_directory, exist_ok=True)
        self.slm.save_pretrained(os.path.join(save_directory, "slm_lora"))

        custom_weights = {
            "patch_merger": self.vision_encoder.patch_merger.state_dict(),
            "time_embedder": self.vision_encoder.time_embedder.state_dict(),
            "temporal_attn": self.vision_encoder.temporal_attn.state_dict(),
            "projector": self.vision_encoder.projector.state_dict(),
            "memory_cell": self.memory_cell.state_dict(),
        }
        torch.save(custom_weights, os.path.join(save_directory, "recurrent_vision_memory.pt"))
        self.tokenizer.save_pretrained(os.path.join(save_directory, "tokenizer"))

    def load_pretrained_weights(self, path: str, device: Optional[str] = None):
        """
        Restores both LoRA and custom visual memory weights from either:
        1. A single bundled .pt file (e.g. 'recurrent_vlm_final_weights.pt')
        2. A folder that has a corresponding .pt archive (e.g. 'recurrent_vlm_final_weights')
        3. A HuggingFace checkpoint directory containing submodules (from scripts/train.py)
        """
        from peft import set_peft_model_state_dict

        device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # Normalize directory to .pt file if unzipped folder is provided
        if os.path.isdir(path):
            pt_candidate = path.rstrip("/\\") + ".pt"
            if os.path.isfile(pt_candidate):
                path = pt_candidate

        # Case 1: Single bundled .pt checkpoint file
        if os.path.isfile(path) and (path.endswith(".pt") or path.endswith(".pth") or path.endswith(".bin")):
            print(f"Loading bundled 3-state checkpoint file: '{path}'...")
            ckpt = torch.load(path, map_location=device)

            # State 1: Trainable Vision Encoder & Projector
            if "vision_encoder" in ckpt:
                self.vision_encoder.load_state_dict(ckpt["vision_encoder"], strict=False)
                print(" -> Loaded Vision Encoder & Projector weights.")

            # State 2: 64-Slot Recurrent Visual Memory Cell
            if "memory_cell" in ckpt:
                self.memory_cell.load_state_dict(ckpt["memory_cell"])
                print(" -> Loaded Recurrent Memory Cell weights.")

            # State 3: Qwen2.5 LoRA Adapters
            if "slm_lora" in ckpt:
                # Filter to only genuine LoRA adapter parameters (ignore any frozen base layer weights)
                lora_dict = {k: v for k, v in ckpt["slm_lora"].items() if "lora_" in k}
                if not lora_dict:
                    lora_dict = ckpt["slm_lora"]
                set_peft_model_state_dict(self.slm, lora_dict)
                print(f" -> Injected Qwen2.5 LoRA adapter weights ({len(lora_dict)} tensors).")

            print("Successfully restored all three states from single package!")
            return

        # Case 2: HuggingFace-style directory layout
        save_directory = path
        v_mem_path = os.path.join(save_directory, "recurrent_vision_memory.pt")
        if os.path.exists(v_mem_path):
            ckpt = torch.load(v_mem_path, map_location=device)
            if "patch_merger" in ckpt:
                self.vision_encoder.patch_merger.load_state_dict(ckpt["patch_merger"])
                self.vision_encoder.time_embedder.load_state_dict(ckpt["time_embedder"])
                self.vision_encoder.temporal_attn.load_state_dict(ckpt["temporal_attn"])
                self.vision_encoder.projector.load_state_dict(ckpt["projector"])
            elif "vision_encoder" in ckpt:
                self.vision_encoder.load_state_dict(ckpt["vision_encoder"], strict=False)

            if "memory_cell" in ckpt:
                self.memory_cell.load_state_dict(ckpt["memory_cell"])

        lora_weights_path = os.path.join(save_directory, "slm_lora", "adapter_model.safetensors")
        if os.path.exists(lora_weights_path):
            from safetensors.torch import load_file
            lora_dict = load_file(lora_weights_path)
            set_peft_model_state_dict(self.slm, lora_dict)
        elif os.path.exists(os.path.join(save_directory, "slm_lora", "adapter_model.bin")):
            lora_dict = torch.load(os.path.join(save_directory, "slm_lora", "adapter_model.bin"), map_location=device)
            set_peft_model_state_dict(self.slm, lora_dict)

        print(f"Successfully reloaded all components from '{save_directory}'!")
