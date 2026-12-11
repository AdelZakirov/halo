"""The MLP adapter starts as its MLP block alone and adds a trainable low-rank MLP beside it."""

import pytest
import torch
from torch import nn

from memory.mlp_adapter import MLPAdapter


def test_it_starts_as_the_block_and_adds_the_low_rank_mlp_once_trained():
    torch.manual_seed(0)
    block = nn.Linear(16, 16).to(torch.bfloat16)
    adapter = MLPAdapter(block, hidden_size=16, rank=4)
    hidden = torch.randn(2, 5, 16, dtype=torch.bfloat16)

    torch.testing.assert_close(adapter(hidden), block(hidden))
    adapter(hidden).float().pow(2).sum().backward()
    assert adapter.adapter[2].weight.grad.abs().amax() > 0

    torch.nn.init.normal_(adapter.adapter[2].weight)
    down, up = adapter.adapter[0].weight, adapter.adapter[2].weight
    expected = block(hidden) + (torch.nn.functional.silu(hidden.float() @ down.T) @ up.T).to(torch.bfloat16)
    torch.testing.assert_close(adapter(hidden), expected)
    assert adapter(hidden).dtype == torch.bfloat16


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
