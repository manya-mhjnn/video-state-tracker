import math
import torch
import torch.nn as nn


class ContinuousTimestampEmbedding(nn.Module):
    """
    Ingests continuous timestamps [B, T].
    Uses Fourier/Sinusoidal frequency expansion + 2-layer MLP to inject
    physical timing (speed, duration, acceleration).
    """
    def __init__(self, embed_dim: int, num_frequencies: int = 32):
        super().__init__()
        self.num_frequencies = num_frequencies
        self.mlp = nn.Sequential(
            nn.Linear(num_frequencies * 2, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim)
        )

    def forward(self, timestamps: torch.Tensor) -> torch.Tensor:
        # timestamps: [B, T] in range [0.0, 1.0]
        B, T = timestamps.shape
        device = timestamps.device

        freq_bands = (2.0 ** torch.arange(self.num_frequencies, device=device)) * math.pi
        angles = timestamps.unsqueeze(-1) * freq_bands
        fourier_features = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)

        # Output shape: [B, T, 1, D_vision] (broadcasts across all N spatial patches)
        fourier_features = fourier_features.to(self.mlp[0].weight.dtype)
        time_embed = self.mlp(fourier_features).unsqueeze(2)
        return time_embed


class TemporalSelfAttention(nn.Module):
    """
    Cross-Frame Self-Attention:
    Each spatial coordinate (x, y) attends across frames [0 ... T-1].
    Computes velocity, trajectory, and motion vectors at O(T^2) cost.
    """
    def __init__(self, dim: int, num_heads: int = 8):
        super().__init__()
        self.temporal_attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, N, D]
        B, T, N, D = x.shape

        # Permute to [(B * N), T, D] so each patch attends strictly across time
        x_temp = x.permute(0, 2, 1, 3).contiguous().view(B * N, T, D)

        attn_out, _ = self.temporal_attn(x_temp, x_temp, x_temp)
        x_temp = self.norm(x_temp + attn_out)

        # Restore back to [B, T, N, D]
        out = x_temp.view(B, N, T, D).permute(0, 2, 1, 3).contiguous()
        return out


class MotionTokenFilterStrategyB(nn.Module):
    """
    Strategy B: Scene Anchor + Dynamic Patch Filter
    - Frame 0 (Anchor): Keeps 100% of spatial patches (N tokens) for full spatial layout.
    - Frames 1 to T-1: Keeps only top-K dynamic patches with highest frame-to-frame displacement,
      plus 1 pooled background summary token for ambient lighting.
    - Slashes token count by ~70% without losing scene context.
    """
    def __init__(
        self,
        motion_keep_ratio: float = 0.25,
        min_tokens: int = 16,
        add_background_summary: bool = True
    ):
        super().__init__()
        self.motion_keep_ratio = motion_keep_ratio
        self.min_tokens = min_tokens
        self.add_background_summary = add_background_summary

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, N, D]
        B, T, N, D = x.shape

        if T <= 1:
            return x.view(B, N, D)

        # 1. Anchor Frame 0: Preserve all N spatial tokens
        frame_0 = x[:, 0]  # [B, N, D]

        # 2. Frames 1 to T-1: Compute temporal displacement ||z_t - z_{t-1}||
        subsequent_frames = x[:, 1:]  # [B, T-1, N, D]
        preceding_frames = x[:, :-1]  # [B, T-1, N, D]
        deltas = torch.norm(subsequent_frames - preceding_frames, dim=-1)  # [B, T-1, N]

        # Dynamic budget K per subsequent frame
        k = max(int(N * self.motion_keep_ratio), self.min_tokens)
        k = min(k, N)

        # Top-K dynamic patch indices: [B, T-1, k]
        topk_indices = torch.topk(deltas, k=k, dim=-1).indices
        topk_expanded = topk_indices.unsqueeze(-1).expand(B, T - 1, k, D)
        dynamic_tokens = torch.gather(subsequent_frames, dim=2, index=topk_expanded)

        # 3. Optional: 1-token summary of static background
        if self.add_background_summary and k < N:
            static_mask = torch.ones(B, T - 1, N, device=x.device, dtype=torch.bool)
            static_mask.scatter_(dim=2, index=topk_indices, value=False)

            static_tokens = subsequent_frames * static_mask.unsqueeze(-1)
            static_count = static_mask.sum(dim=-1, keepdim=True).unsqueeze(-1).clamp(min=1)
            bg_summary = static_tokens.sum(dim=2, keepdim=True) / static_count

            subsequent_tokens = torch.cat([dynamic_tokens, bg_summary], dim=2)
            tokens_per_frame = k + 1
        else:
            subsequent_tokens = dynamic_tokens
            tokens_per_frame = k

        # 4. Concatenate: Anchor Frame 0 + Dynamic Frames -> [B, L_visual, D]
        subsequent_flattened = subsequent_tokens.reshape(B, (T - 1) * tokens_per_frame, D)
        output_tokens = torch.cat([frame_0, subsequent_flattened], dim=1)  # [B, L_visual, D]

        return output_tokens
