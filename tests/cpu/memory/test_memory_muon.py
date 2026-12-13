"""Muon on the memory's matrices: it takes the matrices whose both sides are above 1, steps them at the learning rate
its group holds at that step, and moves none of them on a step with a non-finite gradient."""

import torch
from torch import nn

from memory.train import MemoryMuon


def _memory() -> nn.Module:
    torch.manual_seed(0)
    return nn.ModuleDict({"project": nn.Linear(6, 4), "gate": nn.Linear(6, 1), "norm": nn.RMSNorm(6)})


def test_muon_takes_the_matrices_whose_both_sides_are_above_one():
    taken = [name for name, _ in MemoryMuon.takes(list(_memory().named_parameters()))]
    assert taken == ["project.weight"]


def test_a_step_moves_the_matrices_at_the_groups_learning_rate():
    memory = _memory()
    weight = memory["project"].weight
    group = {"lr": 0.0}
    muon = MemoryMuon([weight], group)
    weight.grad = torch.randn_like(weight)
    before = weight.detach().clone()
    muon.on_optimizer_step(None, None, None)
    assert torch.equal(weight, before)
    group["lr"] = 0.01
    muon.on_optimizer_step(None, None, None)
    assert not torch.allclose(weight, before)


def test_a_step_with_a_non_finite_gradient_moves_nothing():
    weight = _memory()["project"].weight
    muon = MemoryMuon([weight], {"lr": 0.01})
    weight.grad = torch.randn_like(weight)
    weight.grad[0, 0] = float("nan")
    before = weight.detach().clone()
    muon.on_optimizer_step(None, None, None)
    assert torch.equal(weight, before)
