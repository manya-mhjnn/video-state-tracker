from typing import Optional
import torch
import torch.nn as nn
from transformers import AutoModel

from .patch_merger import SpatialPatchMerger
from .temporal_modules import (
    ContinuousTimestampEmbedding,
    TemporalSelfAttention,
    MotionTokenFilterStrategyB,
)


class SurveillanceVisionEncoder(nn.Module):
    """
    Modular Vision Encoder for Surveillance Video Streams:
    - Wraps a high-resolution frozen Vision Transformer (SigLIP-SO400M-384 or CLIP).
    - Uses 2x2 Spatial Patch Merger (preserves fine-grained details).
    - Injects continuous physical timestamps.
    - Applies Factorized Temporal Attention across frames for motion vectors.
    - Applies Motion-Aware Filtering (Strategy B) to prune static background tokens.
    - Projects tokens to SLM hidden dimension (e.g. Qwen2.5-3B).
    """
    def __init__(
        self,
        model_name: str = "google/siglip-so400m-patch14-384",
        slm_hidden_dim: int = 2048,
        freeze_backbone: bool = True,
        use_patch_merger: bool = True,
        enable_timestamp_embed: bool = True,
        enable_temporal_attention: bool = True,
        enable_motion_filter: bool = True,
        motion_keep_ratio: float = 0.25,
    ):
        super().__init__()
        self.model_name = model_name
        self.slm_hidden_dim = slm_hidden_dim
        self.use_patch_merger = use_patch_merger
        self.enable_timestamp_embed = enable_timestamp_embed
        self.enable_temporal_attention = enable_temporal_attention
        self.enable_motion_filter = enable_motion_filter

        # 1. Load Vision Model
        if "siglip" in model_name.lower():
            siglip_full = AutoModel.from_pretrained(model_name)
            self.vision_model = siglip_full.vision_model
            self.vision_dim = self.vision_model.config.hidden_size
        elif "clip" in model_name.lower():
            clip_full = AutoModel.from_pretrained(model_name)
            self.vision_model = clip_full.vision_model
            self.vision_dim = self.vision_model.config.hidden_size
        else:
            raise ValueError(f"Unsupported vision model: {model_name}")

        # 2. Freeze the Vision Backbone
        if freeze_backbone:
            for param in self.vision_model.parameters():
                param.requires_grad = False
            self.vision_model.eval()

        # 3. Spatial Patch Merger
        if use_patch_merger:
            self.patch_merger = SpatialPatchMerger(dim=self.vision_dim)

        # 4. Continuous Timestamp Embedder
        if enable_timestamp_embed:
            self.time_embedder = ContinuousTimestampEmbedding(embed_dim=self.vision_dim)

        # 5. Factorized Temporal Attention
        if enable_temporal_attention:
            self.temporal_attn = TemporalSelfAttention(dim=self.vision_dim, num_heads=8)

        # 6. Motion Token Filter (Strategy B)
        if enable_motion_filter:
            self.motion_filter = MotionTokenFilterStrategyB(
                motion_keep_ratio=motion_keep_ratio,
                add_background_summary=True
            )

        # 7. Trainable Multimodal Projection Layer: Vision Dim -> SLM Dim
        self.projector = nn.Sequential(
            nn.Linear(self.vision_dim, slm_hidden_dim),
            nn.GELU(),
            nn.Linear(slm_hidden_dim, slm_hidden_dim)
        )

    def forward(
        self,
        video_tensor: torch.Tensor,
        timestamps: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Inputs:
            video_tensor: [B, T, C, H, W]
            timestamps:   [B, T] (continuous normalized timestamps in [0.0, 1.0])
        Output:
            visual_tokens: [B, L_visual, D_slm]
        """
        B, T, C, H, W = video_tensor.shape

        # Step A: 2D Spatial Extraction in parallel across all frames
        flat_frames = video_tensor.view(B * T, C, H, W)
        with torch.no_grad():
            vision_outputs = self.vision_model(pixel_values=flat_frames)
            patch_tokens = vision_outputs.last_hidden_state

            # If using CLIP, discard the [CLS] token if present
            num_tokens = patch_tokens.shape[1]
            grid_side = int((num_tokens - 1) ** 0.5)
            if "clip" in self.model_name.lower() and (grid_side * grid_side == num_tokens - 1):
                patch_tokens = patch_tokens[:, 1:, :]

        # Step B: 2x2 Spatial Patch Merging
        if self.use_patch_merger:
            D = patch_tokens.shape[-1]
            H_p = W_p = int(patch_tokens.shape[1] ** 0.5)
            spatial_grid = patch_tokens.view(B * T, H_p, W_p, D)
            merged_grid = self.patch_merger(spatial_grid)
            patch_tokens = merged_grid.reshape(B * T, -1, D)

        N = patch_tokens.shape[1]

        # Step C: Reshape to Temporal Layout [B, T, N, D]
        video_features = patch_tokens.view(B, T, N, self.vision_dim)

        # Step D: Inject Continuous Physical Timestamps
        if self.enable_timestamp_embed and timestamps is not None:
            time_bias = self.time_embedder(timestamps)
            video_features = video_features + time_bias

        # Step E: Temporal Attention (Motion Vectors)
        if self.enable_temporal_attention:
            video_features = self.temporal_attn(video_features)

        # Step F: Motion-Aware Filtering (Strategy B)
        if self.enable_motion_filter:
            compact_features = self.motion_filter(video_features)
        else:
            compact_features = video_features.view(B, T * N, self.vision_dim)

        # Step G: Project to SLM Hidden Space -> [B, L_visual, D_slm]
        visual_tokens = self.projector(compact_features)

        return visual_tokens
