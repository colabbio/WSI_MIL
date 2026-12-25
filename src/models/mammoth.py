"""
MAMMOTH (MAtrix-factorized Mixture Module of Transformation Heads).

Parameter-efficient, low-rank multi-head soft Mixture-of-Experts (MoE)
drop-in replacement for the initial linear projection layer in MIL models.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class MammothProjection(nn.Module):
    """Low-rank factorized multi-head soft MoE projection layer.

    Routes each instance embedding via cosine/scaled similarity against
    learnable morphological slot prototypes to specialized low-rank
    mini-experts, preserving the output dimensionality of ``nn.Linear``.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        num_heads: int = 4,
        num_experts: int = 8,
        rank: int = 16,
    ):
        super().__init__()
        if output_dim % num_heads != 0:
            raise ValueError(
                f"output_dim ({output_dim}) must be divisible by num_heads ({num_heads})"
            )
        if rank <= 0:
            raise ValueError(f"rank must be positive, got {rank}")

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.num_heads = num_heads
        self.num_experts = num_experts
        self.rank = rank
        self.head_dim = output_dim // num_heads

        # Learnable slot prototypes for soft similarity-based routing
        self.slots = nn.Parameter(torch.empty(num_heads, num_experts, input_dim))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07)))

        # Low-rank factorized mini-experts per head: (H, E, D_in, r) and (H, E, r, D_head)
        self.w_down = nn.Parameter(
            torch.empty(num_heads, num_experts, input_dim, rank)
        )
        self.w_up = nn.Parameter(
            torch.empty(num_heads, num_experts, rank, self.head_dim)
        )
        self.bias = nn.Parameter(torch.zeros(num_heads, self.head_dim))

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.slots, std=1.0 / math.sqrt(self.input_dim))
        nn.init.kaiming_uniform_(self.w_down, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.w_up, a=math.sqrt(5))
        nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project input embeddings of shape ``(..., input_dim)`` to ``(..., output_dim)``."""
        x_norm = F.normalize(x, p=2, dim=-1)
        slots_norm = F.normalize(self.slots, p=2, dim=-1)

        # Soft routing weights: (..., H, E)
        scale = self.logit_scale.exp().clamp(max=100.0)
        routing_logits = torch.einsum("...i,hei->...he", x_norm, slots_norm) * scale
        dispatch = F.softmax(routing_logits, dim=-1)

        # Low-rank expert transformation and weighted aggregation across experts
        h_down = torch.einsum("...i,heir->...her", x, self.w_down)
        h_up = torch.einsum("...her,herk->...hek", h_down, self.w_up)
        out_heads = torch.einsum("...he,...hek->...hk", dispatch, h_up) + self.bias

        return out_heads.reshape(*x.shape[:-1], self.output_dim)
