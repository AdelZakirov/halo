"""The moving average of the trained weights: it starts at the weights, moves toward them by 1 - decay after each
optimizer step, and `swapped` puts it in their place and gives the weights back after, even when the body raises."""

import pytest
import torch

from memory.train import WeightAverage


def test_the_average_follows_the_weights_and_swaps_back():
    weight = torch.nn.Parameter(torch.zeros(3, dtype=torch.bfloat16))
    average = WeightAverage([weight], decay=0.75)
    with torch.no_grad():
        weight.fill_(1.0)
    average.on_step_end(None, None, None)
    average.on_step_end(None, None, None)
    assert torch.allclose(average.average[0], torch.full((3,), 1 - 0.75**2))
    with average.swapped():
        assert torch.allclose(weight.float(), torch.full((3,), 0.4375))
    assert torch.equal(weight, torch.ones(3, dtype=torch.bfloat16))
    with pytest.raises(RuntimeError), average.swapped():
        raise RuntimeError
    assert torch.equal(weight, torch.ones(3, dtype=torch.bfloat16))
