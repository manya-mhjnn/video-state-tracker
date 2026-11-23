import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialPatchMerger(nn.Module):
    """
    2x2 Spatial Patch Merger (Qwen2-VL Style - Preserves Small Objects):
    - Gathers 2x2 spatial neighboring patch tokens.
    - Concatenates channels: 4 * D_vision.
    - Linearly projects back down to D_vision with LayerNorm.
    - Handles odd spatial grids (e.g. 27x27 in SigLIP-384) via replicate padding.
    """
    def __init__(self, dim: int):
        super().__init__()
        self.reduction = nn.Linear(dim * 4, dim, bias=False)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input x: [B*T, H, W, D]
        B_T, H, W, D = x.shape

        pad_h = H % 2
        pad_w = W % 2
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h), mode="replicate")
            H += pad_h
            W += pad_w

        # Group 2x2 blocks: [B*T, H//2, 2, W//2, 2, D]
        x = x.view(B_T, H // 2, 2, W // 2, 2, D)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous()
        x = x.view(B_T, H // 2, W // 2, 4 * D)

        x = self.reduction(x)
        x = self.norm(x)
        return x
