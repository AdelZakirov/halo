#!/usr/bin/env python
"""``patch_lora_linear_scaling`` on CUDA in bf16 at Inkling-2-Mini's attention shapes: one input feeding four LoRA
projections and two frozen linears, as a layer's attention input does, gives PEFT's outputs, input gradient and adapter
gradients bit for bit, with every LoRA call on the folded path. With ``HALO_LORA_FOLDED_SUMS`` the two sums run inside
the GEMMs: no elementwise add is left and the adapter gradients keep their bits."""

import os
from unittest import mock

import torch
from peft import LoraConfig, get_peft_model
from peft.tuners.lora.layer import Linear as LoraLinear
from torch import nn
from torch.profiler import ProfilerActivity, profile

import halo.models.lora_folded_scaling as folded
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

DEV = "cuda"
HIDDEN = 2304
# Output widths of the projections reading one attention input: LoRA on the first four, frozen plain linears after.
LORA_OUTPUTS = {"q": 3072, "k": 1024, "v": 1024, "rel": 384}
PLAIN_OUTPUTS = {"sink": 24, "gate": 3072}
FUSED_SUMS = {"HALO_LORA_FOLDED_SUMS": "1"}


def _projections(seed: int) -> nn.Module:
    torch.manual_seed(seed)
    layers = nn.ModuleDict(
        {name: nn.Linear(HIDDEN, width, bias=False) for name, width in {**LORA_OUTPUTS, **PLAIN_OUTPUTS}.items()}
    )
    model = get_peft_model(
        nn.ModuleDict({"proj": layers}), LoraConfig(r=16, lora_alpha=32, target_modules=list(LORA_OUTPUTS))
    )
    model.to(DEV, torch.bfloat16)
    for module in model.modules():
        if isinstance(module, LoraLinear):
            nn.init.normal_(module.lora_B["default"].weight, std=0.02)
    return model


def _step(model: nn.Module, x: torch.Tensor, grads: dict[str, torch.Tensor]) -> list[torch.Tensor]:
    """The outputs, then ``x``'s gradient and every adapter weight's gradient in name order."""
    x = x.detach().requires_grad_(True)
    layers = model.base_model.model["proj"]
    outputs = {name: layers[name](x) for name in grads}
    torch.autograd.backward([outputs[name] for name in grads], [grads[name] for name in grads])
    adapters = [param.grad for name, param in sorted(model.named_parameters()) if param.requires_grad]
    return [*(outputs[name].detach() for name in grads), x.grad, *adapters]


def test_shared_input_keeps_peft_bits(tokens: int):
    model = _projections(0)
    generator = torch.Generator(device=DEV).manual_seed(tokens)
    x = torch.randn(1, tokens, HIDDEN, device=DEV, dtype=torch.bfloat16, generator=generator)
    widths = {**LORA_OUTPUTS, **PLAIN_OUTPUTS}
    grads = {
        name: torch.randn(1, tokens, width, device=DEV, dtype=torch.bfloat16, generator=generator)
        for name, width in widths.items()
    }
    stock = _step(model, x, grads)
    model.zero_grad(set_to_none=True)
    with mock.patch.object(LoraLinear, "forward", LoraLinear.forward):
        folded.patch_lora_linear_scaling()
        with mock.patch.object(folded._FoldedLoraLinear, "apply", wraps=folded._FoldedLoraLinear.apply) as apply:
            patched = _step(model, x, grads)
    if apply.call_count != len(LORA_OUTPUTS):
        raise AssertionError(f"{apply.call_count} LoRA calls took the folded path, expected {len(LORA_OUTPUTS)}")
    for index, (want, got) in enumerate(zip(stock, patched, strict=True)):
        if not torch.equal(want, got):
            raise AssertionError(
                f"tensor {index} of {len(stock)} differs at {tokens} tokens: max |diff| "
                f"{(want.float() - got.float()).abs().max().item():.3e}"
            )


def _folded_step(model: nn.Module, x: torch.Tensor, grads: dict[str, torch.Tensor], env: dict) -> list[torch.Tensor]:
    model.zero_grad(set_to_none=True)
    with mock.patch.dict(os.environ, env), mock.patch.object(LoraLinear, "forward", LoraLinear.forward):
        folded.patch_lora_linear_scaling()
        return _step(model, x, grads)


def test_fused_sums_keep_the_adapter_gradients(tokens: int):
    model = _projections(1)
    generator = torch.Generator(device=DEV).manual_seed(tokens + 1)
    x = torch.randn(1, tokens, HIDDEN, device=DEV, dtype=torch.bfloat16, generator=generator)
    grads = {
        name: torch.randn(1, tokens, width, device=DEV, dtype=torch.bfloat16, generator=generator)
        for name, width in {**LORA_OUTPUTS, **PLAIN_OUTPUTS}.items()
    }
    separate, fused = _folded_step(model, x, grads, {}), _folded_step(model, x, grads, FUSED_SUMS)
    outputs = len(grads) + 1
    for index, (want, got) in enumerate(zip(separate[outputs:], fused[outputs:], strict=True)):
        assert torch.equal(want, got), f"adapter gradient {index} changed with the sums in the GEMMs"
    for index, (want, got) in enumerate(zip(separate[:outputs], fused[:outputs], strict=True)):
        error = ((got.float() - want.float()).norm() / want.float().norm()).item()
        assert error < 1e-2, f"output or input gradient {index} moved {error:.2e}, more than one bf16 rounding"


def _one_lora_layer() -> nn.Module:
    torch.manual_seed(2)
    model = get_peft_model(
        nn.ModuleDict({"proj": nn.ModuleDict({"q": nn.Linear(HIDDEN, 3072, bias=False)})}),
        LoraConfig(r=16, lora_alpha=32, target_modules=["q"]),
    ).to(DEV, torch.bfloat16)
    nn.init.normal_(model.base_model.model["proj"]["q"].lora_B["default"].weight, std=0.02)
    return model


def test_fused_sums_run_no_elementwise_add():
    model = _one_lora_layer()
    x = torch.randn(1, 4096, HIDDEN, device=DEV, dtype=torch.bfloat16)
    grads = {"q": torch.randn(1, 4096, 3072, device=DEV, dtype=torch.bfloat16)}
    adds = {}
    for label, env in (("separate", {}), ("fused", FUSED_SUMS)):
        _folded_step(model, x, grads, env)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            _folded_step(model, x, grads, env)
            torch.cuda.synchronize()
        adds[label] = sum(event.count for event in prof.key_averages() if "CUDAFunctor_add" in event.key)
    assert adds["separate"] >= 2, f"the separate sums ran {adds['separate']} add kernels, so this counts nothing"
    assert adds["fused"] == 0, f"{adds['fused']} add kernels left with the sums in the GEMMs"
    log(f"  add kernels per call: {adds['separate']} separate, none fused PASS")


@gpu_test_main(exact_world_size=1, prefix="lora_folded_scaling", partial_state=False)
def run(ctx) -> dict:
    log(f"Folded LoRA scaling tests on {torch.cuda.get_device_name()}")
    checks: dict[str, bool] = {}
    for tokens in (1024, 20480):
        record_check(
            checks, f"shared_input_keeps_peft_bits_{tokens}", lambda t=tokens: test_shared_input_keeps_peft_bits(t)
        )
        record_check(
            checks,
            f"fused_sums_keep_the_adapter_gradients_{tokens}",
            lambda t=tokens: test_fused_sums_keep_the_adapter_gradients(t),
        )
    record_check(checks, "fused_sums_run_no_elementwise_add", test_fused_sums_run_no_elementwise_add)
    return {"checks": checks}


if __name__ == "__main__":
    run()
