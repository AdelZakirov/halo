#!/usr/bin/env python
"""``patch_lora_linear_scaling`` folds a LoRA ``Linear``'s scaling into its B GEMMs only for a call PEFT would run as
plain LoRA with a power-of-two scaling, and there gives PEFT's output and gradients exactly (fp32 on CPU; the bf16
shapes run on the GPU); every other call runs PEFT's own forward."""

from __future__ import annotations

import pytest
import torch
from peft import LoraConfig, get_peft_model
from peft.tuners.lora.layer import Linear as LoraLinear
from torch import nn

import halo.models.lora_folded_scaling as folded


@pytest.fixture
def patched(monkeypatch):
    """The patch applied for one test, PEFT's forward back afterwards; the folded path's calls counted."""
    monkeypatch.setattr(LoraLinear, "forward", LoraLinear.forward)
    folded.patch_lora_linear_scaling()
    folded.patch_lora_linear_scaling()
    calls = []
    apply = folded._FoldedLoraLinear.apply

    def counting_apply(*args):
        calls.append(args)
        return apply(*args)

    monkeypatch.setattr(folded._FoldedLoraLinear, "apply", counting_apply)
    return calls


def _layer(*, alpha: int = 32, dropout: float = 0.0, dora: bool = False, adapters: int = 1) -> nn.Module:
    torch.manual_seed(0)
    model = get_peft_model(
        nn.ModuleDict({"proj": nn.Linear(24, 40, bias=False)}),
        LoraConfig(r=8, lora_alpha=alpha, lora_dropout=dropout, use_dora=dora, target_modules=["proj"]),
    )
    for index in range(1, adapters):
        model.add_adapter(f"extra{index}", LoraConfig(r=8, lora_alpha=alpha, target_modules=["proj"]))
    if adapters > 1:
        model.base_model.set_adapter(["default", *(f"extra{index}" for index in range(1, adapters))])
    for module in model.modules():
        if isinstance(module, LoraLinear):
            for weight in module.lora_B.values():
                nn.init.normal_(weight.weight, std=0.5)
    return model


def _forward_backward(model: nn.Module, x: torch.Tensor) -> list[torch.Tensor]:
    x = x.detach().requires_grad_(True)
    out = model.base_model.model["proj"](x)
    # Two consumers of x: the projection, and x itself through a second path, so x's gradient is a sum.
    (out.sin().sum() + x.cos().sum()).backward()
    return [out.detach(), x.grad, *(p.grad for _, p in sorted(model.named_parameters()) if p.requires_grad)]


def _stock_then_patched(model: nn.Module, monkeypatch) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    # 2-D rows: CPU matmul folds a 3-D input in the backward differently from the GPU, where Mini's 3-D calls are
    # checked bit for bit.
    x = torch.randn(10, 24, generator=torch.Generator().manual_seed(1))
    with monkeypatch.context() as stock_context:
        stock_context.setattr(LoraLinear, "forward", folded._peft_forward)
        stock = _forward_backward(model, x)
    model.zero_grad(set_to_none=True)
    return stock, _forward_backward(model, x)


def _assert_equal(stock: list[torch.Tensor], patched: list[torch.Tensor]) -> None:
    assert len(stock) == len(patched)
    for want, got in zip(stock, patched, strict=True):
        assert torch.equal(want, got)


@pytest.mark.parametrize("alpha", [8, 16, 32, 4])
def test_a_power_of_two_scaling_folds_and_keeps_every_value(patched, monkeypatch, alpha):
    stock, folded_values = _stock_then_patched(_layer(alpha=alpha), monkeypatch)
    assert len(patched) == 1
    _assert_equal(stock, folded_values)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"alpha": 12},  # scaling 1.5
        {"dropout": 0.1},
        {"dora": True},
        {"adapters": 2},
    ],
    ids=["scaling-not-a-power-of-two", "dropout", "dora", "two-active-adapters"],
)
def test_any_other_call_runs_peft(patched, monkeypatch, kwargs):
    model = _layer(**kwargs)
    model.eval()  # dropout off, so the two runs draw nothing
    stock, other = _stock_then_patched(model, monkeypatch)
    assert patched == []
    _assert_equal(stock, other)


def test_a_disabled_or_merged_adapter_runs_peft(patched):
    model = _layer()
    layer = model.base_model.model["proj"]
    x = torch.randn(3, 24)
    with model.disable_adapter():
        layer(x)
    layer.merge(adapter_names=["default"])
    layer(x)
    assert patched == []


def test_a_frozen_input_takes_no_gradient(patched):
    model = _layer()
    out = model.base_model.model["proj"](torch.randn(3, 24))
    out.sum().backward()
    assert len(patched) == 1
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
