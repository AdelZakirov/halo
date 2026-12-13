"""A gate scale multiplies a gated memory's found weights alone, compounds with an earlier scale in the config, and
refuses a memory without a gate."""

import pytest
import torch

from memory.gate_scale import scale_found

pytestmark = pytest.mark.cpu


def _saved(prefix: str = "matrix.", config: dict | None = None) -> dict:
    memory = {f"{prefix}found.weight": torch.full((1, 8), 0.5), f"{prefix}gate.bias": torch.tensor([2.0])}
    return {"memory": memory, "config": config or {"gated": True}}


def test_scales_the_found_weights_and_nothing_else():
    saved = _saved()
    scaled = scale_found(saved, 3.0)
    assert torch.equal(scaled["memory"]["matrix.found.weight"], torch.full((1, 8), 1.5))
    assert torch.equal(scaled["memory"]["matrix.gate.bias"], torch.tensor([2.0]))
    assert scaled["config"] == {"gated": True, "gate_found_scale": 3.0}
    assert torch.equal(saved["memory"]["matrix.found.weight"], torch.full((1, 8), 0.5))


def test_an_earlier_scale_compounds():
    scaled = scale_found(_saved(prefix="", config={"gated": True, "gate_found_scale": 2.0}), 1.5)
    assert torch.equal(scaled["memory"]["found.weight"], torch.full((1, 8), 0.75))
    assert scaled["config"]["gate_found_scale"] == 3.0


def test_refuses_a_memory_without_a_gate():
    with pytest.raises(ValueError, match="gated"):
        scale_found({"memory": {"project.weight": torch.zeros(2)}, "config": {}}, 3.0)
