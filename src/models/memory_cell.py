import torch
import torch.nn as nn
import torch.nn.functional as F


class ContinuousVisualMemoryCell(nn.Module):
    """
    Continuous Visual Memory Cell:
    - Fixed K persistent memory slots (e.g. 64) of dimension D.
    - Intra-Memory Self-Attention: Slots negotiate to prevent tracking redundancy.
    - Elapsed-Time (Delta-tau) Gating: Updates scale with physical seconds.
    - FFN block for non-linear memory reasoning.
    """
    def __init__(
        self,
        hidden_dim: int = 2048,
        num_slots: int = 64,
        num_heads: int = 8,
        ffn_expansion: int = 2,
        dropout: float = 0.1
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_slots = num_slots

        # 1. Learnable Prior Memory State M_0
        self.init_memory = nn.Parameter(torch.randn(1, num_slots, hidden_dim) * 0.02)

        # 2. Elapsed Time (Delta-tau) Projector
        self.delta_time_embed = nn.Sequential(
            nn.Linear(1, hidden_dim // 4),
            nn.GELU(),
            nn.Linear(hidden_dim // 4, hidden_dim)
        )

        # 3. Cross-Attention: Memory queries incoming frame tokens
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        self.norm_m = nn.LayerNorm(hidden_dim)
        self.norm_v = nn.LayerNorm(hidden_dim)

        # 4. Intra-Memory Self-Attention: Slots communicate with each other
        self.slot_self_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        self.norm_self = nn.LayerNorm(hidden_dim)

        # 5. Delta-tau Aware Gated Integration (GRU-style)
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.Sigmoid()
        )
        self.candidate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Tanh()
        )

        # 6. Feed-Forward Network (FFN)
        ffn_dim = hidden_dim * ffn_expansion
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, hidden_dim)
        )
        self.norm_ffn = nn.LayerNorm(hidden_dim)
        self.norm_out = nn.LayerNorm(hidden_dim)

    def write_step(
        self,
        memory: torch.Tensor,
        frame_tokens: torch.Tensor,
        delta_tau: torch.Tensor
    ) -> torch.Tensor:
        B = frame_tokens.shape[0]

        # Step A: Memory queries the frame tokens
        q_m = self.norm_m(memory)
        v_t = self.norm_v(frame_tokens)
        delta_m, _ = self.cross_attn(query=q_m, key=v_t, value=v_t)

        target_dtype = self.delta_time_embed[0].weight.dtype
        dt_input = delta_tau.view(B, 1, 1).to(target_dtype)

        # Step B: Elapsed Time-Conditioned Gating
        dt_emb = self.delta_time_embed(dt_input).expand(B, self.num_slots, self.hidden_dim)
        gate_input = torch.cat([delta_m, memory, dt_emb], dim=-1)
        cand_input = torch.cat([delta_m, memory], dim=-1)

        z = self.gate(gate_input)
        c = self.candidate(cand_input)

        memory = (1.0 - z) * memory + z * c
        memory = self.norm_out(memory)

        # Step C: Intra-Memory Self-Attention (Slot Disentanglement)
        q_self = self.norm_self(memory)
        slot_context, _ = self.slot_self_attn(query=q_self, key=q_self, value=q_self)
        memory = memory + slot_context

        # Step D: Feed-Forward Network
        memory = memory + self.ffn(self.norm_ffn(memory))

        return memory

    def forward(
        self,
        visual_tokens: torch.Tensor,
        timestamps_seq: torch.Tensor,
        anchor_tokens: int = 196
    ) -> torch.Tensor:
        """
        Inputs:
            visual_tokens:  [B, L_visual, D] or [B, T, N, D]
            timestamps_seq: [B, T]
        Output:
            memory: [B, num_slots, D]
        """
        B, T = timestamps_seq.shape
        device = timestamps_seq.device

        # Handle 3D tensor (anchor + dynamic tokens) vs 4D tensor
        if visual_tokens.dim() == 3:
            frame_0_tokens = visual_tokens[:, :anchor_tokens, :]
            remaining_tokens = visual_tokens[:, anchor_tokens:, :]
            tokens_per_frame = remaining_tokens.shape[1] // max(T - 1, 1)
            dynamic_frames = remaining_tokens.view(B, T - 1, tokens_per_frame, self.hidden_dim)
        elif visual_tokens.dim() == 4:
            frame_0_tokens = visual_tokens[:, 0, :, :]
            dynamic_frames = visual_tokens[:, 1:, :, :]
        else:
            raise ValueError(f"Expected 3D or 4D tensor, got shape {visual_tokens.shape}")

        # 1. Initialize Memory Prior M_0: [B, num_slots, D]
        memory = self.init_memory.repeat(B, 1, 1)

        # 2. Anchor Priming (Frame 0)
        dt_0 = torch.zeros(B, device=device)
        memory = self.write_step(memory, frame_0_tokens, delta_tau=dt_0)

        # 3. Dynamic Rollout (Frames 1..T-1)
        for t in range(1, T):
            frame_v_t = dynamic_frames[:, t - 1]
            delta_tau = torch.clamp(timestamps_seq[:, t] - timestamps_seq[:, t - 1], min=1e-5)
            memory = self.write_step(memory, frame_v_t, delta_tau=delta_tau)

        return memory
