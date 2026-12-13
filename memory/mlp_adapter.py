"""A low-rank MLP beside a model's MLP block, for a model whose MLP PEFT's LoRA cannot target (Mini's experts are 3D
parameters)."""

import torch
from torch import nn


class MLPAdapter(nn.Module):
    """A decoder layer's MLP block with a low-rank MLP beside it, down, SiLU, up, in fp32 (the parallel adapter of He
    et al., 2022). The up projection starts at zero, so the block computes what it did before training."""

    def __init__(self, mlp: nn.Module, hidden_size: int, rank: int):
        super().__init__()
        self.mlp = mlp
        self.adapter = nn.Sequential(
            nn.Linear(hidden_size, rank, bias=False), nn.SiLU(), nn.Linear(rank, hidden_size, bias=False)
        )
        nn.init.zeros_(self.adapter[2].weight)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.mlp(hidden) + self.adapter(hidden.float()).to(hidden.dtype)
