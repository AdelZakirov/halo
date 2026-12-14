#!/usr/bin/env python
"""Frozen LoRA base weights on rowwise e4m3 copies (``frozen_linear_fp8_rowwise``, ``HALO_FROZEN_LORA_BASE_FP8``) at
Inkling-2-Mini's attention shapes on SM90 and SM100: the GEMM and its input gradient stay within e4m3's error of bf16 and
accumulate in fp32, only layers both of whose widths reach ``FP8_MIN_FEATURES`` take a copy, and the folded LoRA call
over an FP8 base keeps every adapter gradient and every other layer's output bit for bit; a compiled call over several
layers reads each layer's own copies."""

from unittest import mock

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from peft.tuners.lora.layer import Linear as LoraLinear
from torch import nn

import halo.models.lora_folded_scaling as folded
from halo.hardware import is_blackwell_gpu, is_hopper_gpu
from halo.kernels.lowp.frozen_linear_fp8_rowwise import (
    build_frozen_rowwise_fp8_linear,
    cast_rows_to_e4m3,
    rowwise_fp8_linear,
    rowwise_fp8_linear_input_grad,
)
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

DEV = "cuda"
HIDDEN = 2304
# Mini's query and output projections, the two wide enough to run on FP8, and its key projection, which is not.
SHAPES = {"q": (HIDDEN, 3072), "o": (3072, HIDDEN)}
LORA_OUTPUTS = {"q": 3072, "k": 1024}
# e4m3 keeps 3 mantissa bits: a GEMM of two cast operands moves its output by about 4% of its scale (measured 3.7%).
GEMM_RELATIVE_ERROR = 0.06
# Against an fp64 product of the same e4m3 operands, the largest output error over its largest output: fp32
# accumulation leaves bf16's rounding, 2.6e-3 to 3.1e-3 here; Hopper's fast accumulation reaches 4.6e-3 to 5.8e-3.
ACCUMULATION_MAX_ERROR = 4e-3


def _relative(error: torch.Tensor, reference: torch.Tensor) -> float:
    return (error.float().norm() / reference.float().norm()).item()


def test_the_gemm_and_its_gradient_stay_within_e4m3_error():
    generator = torch.Generator(device=DEV).manual_seed(0)
    for name, (k, n) in SHAPES.items():
        weight = (torch.randn(n, k, device=DEV, generator=generator) * 0.02).bfloat16()
        fp8 = build_frozen_rowwise_fp8_linear(weight)
        for tokens in (1000, 8192):
            x = torch.randn(tokens, k, device=DEV, generator=generator).bfloat16()
            grad = torch.randn(tokens, n, device=DEV, generator=generator).bfloat16()
            out, dx = rowwise_fp8_linear(x, fp8), rowwise_fp8_linear_input_grad(grad, fp8)
            forward_error = _relative(out - F.linear(x, weight), F.linear(x, weight))
            backward_error = _relative(dx - grad @ weight, grad @ weight)
            assert out.dtype == dx.dtype == torch.bfloat16
            assert forward_error < GEMM_RELATIVE_ERROR and backward_error < GEMM_RELATIVE_ERROR, (
                f"{name} at {tokens} tokens: forward {forward_error:.3f}, input gradient {backward_error:.3f}"
            )
            # a transposed operand or a scale on the wrong axis would be off by far more than e4m3's error
            assert forward_error > 1e-3 and backward_error > 1e-3, f"{name}: no FP8 rounding, so it ran no FP8"
    log(f"  forward and input gradient within {GEMM_RELATIVE_ERROR:.0%} of bf16 on q and o PASS")


def _dequantized(rows: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return rows.double() * scale.double()[:, None]


def test_the_gemm_accumulates_in_fp32():
    generator = torch.Generator(device=DEV).manual_seed(3)
    for name, (k, n) in SHAPES.items():
        fp8 = build_frozen_rowwise_fp8_linear((torch.randn(n, k, device=DEV, generator=generator) * 0.02).bfloat16())
        x = torch.randn(8192, k, device=DEV, generator=generator).bfloat16()
        grad = torch.randn(8192, n, device=DEV, generator=generator).bfloat16()
        products = {
            "forward": (rowwise_fp8_linear(x, fp8), x, fp8.forward, fp8.forward_scale),
            "input gradient": (rowwise_fp8_linear_input_grad(grad, fp8), grad, fp8.backward, fp8.backward_scale),
        }
        for product, (out, rows, operand, operand_scale) in products.items():
            want = _dequantized(*cast_rows_to_e4m3(rows.contiguous())) @ _dequantized(operand, operand_scale).t()
            error = ((out.double() - want).abs().max() / want.abs().max()).item()
            assert error < ACCUMULATION_MAX_ERROR, f"{name} {product}: {error:.2e}, more than fp32 accumulation leaves"
    log(f"  q and o accumulate within {ACCUMULATION_MAX_ERROR:.0e} of an fp64 product of their e4m3 operands PASS")


def _projections() -> nn.Module:
    torch.manual_seed(0)
    layers = nn.ModuleDict({name: nn.Linear(HIDDEN, width, bias=False) for name, width in LORA_OUTPUTS.items()})
    model = get_peft_model(
        nn.ModuleDict({"proj": layers}), LoraConfig(r=16, lora_alpha=32, target_modules=list(LORA_OUTPUTS))
    )
    model.to(DEV, torch.bfloat16)
    for module in model.modules():
        if isinstance(module, LoraLinear):
            nn.init.normal_(module.lora_B["default"].weight, std=0.02)
    return model


def _step(model: nn.Module, x: torch.Tensor, grads: dict[str, torch.Tensor]):
    x = x.detach().requires_grad_(True)
    layers = model.base_model.model["proj"]
    outputs = {name: layers[name](x) for name in grads}
    torch.autograd.backward([outputs[name] for name in grads], [grads[name] for name in grads])
    adapters = [param.grad.clone() for name, param in sorted(model.named_parameters()) if param.requires_grad]
    model.zero_grad(set_to_none=True)
    return {name: out.detach() for name, out in outputs.items()}, x.grad, adapters


def test_an_fp8_base_keeps_the_adapter_gradients():
    model = _projections()
    generator = torch.Generator(device=DEV).manual_seed(1)
    x = torch.randn(1, 4096, HIDDEN, device=DEV, dtype=torch.bfloat16, generator=generator)
    grads = {
        name: torch.randn(1, 4096, width, device=DEV, dtype=torch.bfloat16, generator=generator)
        for name, width in LORA_OUTPUTS.items()
    }
    layers = model.base_model.model["proj"]
    with mock.patch.object(LoraLinear, "forward", LoraLinear.forward):
        folded.patch_lora_linear_scaling()
        bf16_outputs, bf16_dx, bf16_adapters = _step(model, x, grads)
        assert folded.apply_frozen_lora_base_fp8(model) == 1, "only q is wide enough both ways"
        assert hasattr(layers["q"].base_layer, "fp8_rowwise_forward")
        assert not hasattr(layers["k"].base_layer, "fp8_rowwise_forward")
        assert "fp8_rowwise_forward" not in layers["q"].base_layer.state_dict(), "the copies are saved with the model"
        fp8_outputs, fp8_dx, fp8_adapters = _step(model, x, grads)
    for index, (want, got) in enumerate(zip(bf16_adapters, fp8_adapters, strict=True)):
        assert torch.equal(want, got), f"adapter gradient {index} changed with the base on FP8"
    assert torch.equal(bf16_outputs["k"], fp8_outputs["k"]), "the narrow k projection left bf16"
    q_error = _relative(fp8_outputs["q"] - bf16_outputs["q"], bf16_outputs["q"])
    dx_error = _relative(fp8_dx - bf16_dx, bf16_dx)
    assert 1e-3 < q_error < GEMM_RELATIVE_ERROR, f"q output {q_error:.3e} off bf16"
    assert 1e-3 < dx_error < GEMM_RELATIVE_ERROR, f"input gradient {dx_error:.3e} off bf16"
    log(f"  adapter gradients bit for bit, q {q_error:.3f} and input gradient {dx_error:.3f} off bf16 PASS")


def test_a_compiled_call_reads_each_layer_s_own_copies():
    torch.manual_seed(2)
    model = get_peft_model(
        nn.ModuleDict({"proj": nn.ModuleDict({name: nn.Linear(3072, HIDDEN, bias=False) for name in ("o0", "o1")})}),
        LoraConfig(r=16, lora_alpha=32, target_modules=["o0", "o1"]),
    ).to(DEV, torch.bfloat16)
    layers = model.base_model.model["proj"]
    for module in model.modules():
        if isinstance(module, LoraLinear):
            nn.init.zeros_(module.lora_B["default"].weight)
    x = torch.randn(1, 1024, 3072, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    with mock.patch.object(LoraLinear, "forward", LoraLinear.forward):
        folded.patch_lora_linear_scaling()
        assert folded.apply_frozen_lora_base_fp8(model) == 2
        # one compiled function over both layers, as the compiled decoder layers call their projections
        call = torch.compile(lambda layer, rows: layer(rows), dynamic=False)
        for name in ("o0", "o1"):
            got = call(layers[name], x).detach()
            want = F.linear(x.detach(), layers[name].base_layer.weight)
            error = _relative(got - want, want)
            assert 1e-3 < error < GEMM_RELATIVE_ERROR, f"{name} under compile: {error:.3f} off its own bf16 weight"
    torch._dynamo.reset()
    log("  a compiled call over two layers reads each layer's own e4m3 copies PASS")


@gpu_test_main(exact_world_size=1, prefix="frozen_linear_fp8_rowwise", partial_state=False)
def run(ctx) -> dict:
    log(f"Rowwise FP8 frozen LoRA base tests on {torch.cuda.get_device_name()}")
    checks: dict[str, bool] = {}
    if not (is_hopper_gpu() or is_blackwell_gpu()):
        log("  rowwise FP8 GEMM runs on SM90 and SM100 only; nothing to check here")
        return {"checks": checks}
    # the folded calls here run 1,024 rows, below the SM100 row floor
    mock.patch.object(folded, "FP8_MIN_ROWS_SM100", 0).start()
    record_check(checks, "gemm_within_e4m3_error", test_the_gemm_and_its_gradient_stay_within_e4m3_error)
    record_check(checks, "gemm_accumulates_in_fp32", test_the_gemm_accumulates_in_fp32)
    record_check(checks, "fp8_base_keeps_adapter_gradients", test_an_fp8_base_keeps_the_adapter_gradients)
    record_check(checks, "compiled_call_reads_own_copies", test_a_compiled_call_reads_each_layer_s_own_copies)
    return {"checks": checks}


if __name__ == "__main__":
    run()
