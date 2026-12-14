"""PEFT's LoRA ``Linear`` with its scaling multiplied inside the B GEMM, as the GEMM's ``alpha``, where the scaling is a
power of two: the output and every gradient keep PEFT's bits, and each call runs two elementwise kernels fewer. Its
frozen base weight can also run on rowwise e4m3 copies (``HALO_FROZEN_LORA_BASE_FP8``), and the two sums PEFT runs as
elementwise adds can run inside the adapter's GEMMs (``HALO_LORA_FOLDED_SUMS``)."""

from __future__ import annotations

import logging
import math

import torch
import torch.nn.functional as F
from peft.tuners.lora.layer import Linear as LoraLinear
from torch import nn

from halo.env import env_flag
from halo.hardware import is_blackwell_gpu, is_hopper_gpu
from halo.kernels.lowp.frozen_linear_fp8_rowwise import (
    FrozenRowwiseFP8Linear,
    build_frozen_rowwise_fp8_linear,
    rowwise_fp8_linear,
    rowwise_fp8_linear_input_grad,
)
from halo.models.gradient_checkpointing import patch_layer_forward

logger = logging.getLogger(__name__)

# A frozen base layer runs on FP8 only when both its widths reach this: a narrower GEMM gains less than its cast costs.
FP8_MIN_FEATURES = 2048
# Rows from which the FP8 GEMM and its row cast beat bf16 at Inkling-2-Mini's query and output widths: on one B300 the
# bf16 GEMM is faster below about 8k rows; on SM90 FP8 wins at every row count.
FP8_MIN_ROWS_SM100 = 8192

_peft_forward = LoraLinear.forward


def _scaled_mm(first: torch.Tensor, second: torch.Tensor, scaling: float) -> torch.Tensor:
    """``first @ second * scaling`` in one GEMM. A power-of-two ``scaling`` commutes with every rounding of a finite,
    normal result, so this equals the product rounded and then multiplied bit for bit."""
    return torch.addmm(first.new_empty(()), first, second, beta=0, alpha=scaling)


def _base_input_grad(flat_grad: torch.Tensor, weight: torch.Tensor, fp8_weight: FrozenRowwiseFP8Linear | None):
    if fp8_weight is None:
        return flat_grad.mm(weight)
    return rowwise_fp8_linear_input_grad(flat_grad, fp8_weight)


class _FoldedLoraLinear(torch.autograd.Function):
    """``base(x) + lora_B(lora_A(x)) * scaling`` with the scaling in the B GEMMs. ``x`` enters twice, as the adapter's
    input and then the base layer's, so its two gradients reach it one after the other, the adapter's first, as PEFT's
    graph delivers them, and their sum with the gradients of ``x``'s other consumers rounds as before. A ``base_input``
    of ``None`` reads ``x`` once and sums inside the GEMMs: the B GEMM adds its product to the base output and the A
    input-gradient GEMM its product to the base input gradient, and ``x`` takes one gradient."""

    @staticmethod
    def forward(ctx, adapter_input, base_input, weight, bias, lora_a, lora_b, scaling, fp8_weight):
        ctx.fused_sums = base_input is None
        if ctx.fused_sums:
            base_input = adapter_input
        if fp8_weight is None:
            base = F.linear(base_input, weight, bias)
        else:
            base = rowwise_fp8_linear(base_input.reshape(-1, base_input.shape[-1]), fp8_weight)
            base = (
                base.view(*base_input.shape[:-1], -1) if bias is None else base.view(*base_input.shape[:-1], -1) + bias
            )
        hidden = F.linear(adapter_input, lora_a)
        flat_hidden = hidden.reshape(-1, hidden.shape[-1])
        ctx.save_for_backward(adapter_input, weight, lora_a, lora_b, hidden)
        ctx.scaling, ctx.fp8_weight = scaling, fp8_weight
        if ctx.fused_sums:
            return base.view(-1, base.shape[-1]).addmm_(flat_hidden, lora_b.t(), alpha=scaling).view(base.shape)
        return base + _scaled_mm(flat_hidden, lora_b.t(), scaling).view(*hidden.shape[:-1], -1)

    @staticmethod
    def backward(ctx, grad):
        adapter_input, weight, lora_a, lora_b, hidden = ctx.saved_tensors
        flat_grad = grad.reshape(-1, grad.shape[-1])
        grad_hidden = _scaled_mm(flat_grad, lora_b, ctx.scaling)
        # Each GEMM takes the operands, in the layout, that autograd's backward of PEFT's linear takes: a weight's
        # gradient comes out in the weight's own layout, ``grad.t() @ input``.
        grad_lora_b = _scaled_mm(flat_grad.t(), hidden.reshape(-1, hidden.shape[-1]), ctx.scaling)
        grad_lora_a = grad_hidden.t().mm(adapter_input.reshape(-1, adapter_input.shape[-1]))
        grad_adapter_input = grad_base_input = None
        if ctx.fused_sums:
            if ctx.needs_input_grad[0]:
                grad_adapter_input = _base_input_grad(flat_grad, weight, ctx.fp8_weight).addmm_(grad_hidden, lora_a)
                grad_adapter_input = grad_adapter_input.view(adapter_input.shape)
            return grad_adapter_input, None, None, None, grad_lora_a, grad_lora_b, None, None
        if ctx.needs_input_grad[0]:
            grad_adapter_input = grad_hidden.mm(lora_a).view(adapter_input.shape)
        if ctx.needs_input_grad[1]:
            grad_base_input = _base_input_grad(flat_grad, weight, ctx.fp8_weight).view(adapter_input.shape)
        return grad_adapter_input, grad_base_input, None, None, grad_lora_a, grad_lora_b, None, None


def _folded_adapter(layer: LoraLinear, x: torch.Tensor, args: tuple, kwargs: dict) -> str | None:
    """The one adapter whose call :class:`_FoldedLoraLinear` runs as PEFT would, else ``None``: plain LoRA with no
    dropout or bias on a frozen ``nn.Linear``, every weight at the input's dtype, and a power-of-two scaling."""
    if type(layer) is not LoraLinear or args or kwargs or layer.disable_adapters or layer.merged:
        return None
    adapters = [adapter for adapter in layer.active_adapters if adapter in layer.lora_A]
    if len(adapters) != 1:
        return None
    (adapter,) = adapters
    base, lora_a, lora_b = layer.base_layer, layer.lora_A[adapter], layer.lora_B[adapter]
    foldable = (
        adapter not in layer.lora_variant
        and isinstance(layer.lora_dropout[adapter], nn.Identity)
        and type(base) is nn.Linear
        and not base.weight.requires_grad
        and (base.bias is None or not base.bias.requires_grad)
        and lora_b.bias is None
        and x.dtype == base.weight.dtype == lora_a.weight.dtype == lora_b.weight.dtype
        and math.frexp(layer.scaling[adapter])[0] == 0.5
    )
    return adapter if foldable else None


def _fp8_base_weight(base: nn.Linear, rows: int) -> FrozenRowwiseFP8Linear | None:
    # Buffers of the base layer itself, so a compiled caller reads each layer's own copies.
    if not hasattr(base, "fp8_rowwise_forward") or rows < base.fp8_rowwise_min_rows:
        return None
    return FrozenRowwiseFP8Linear(*(getattr(base, f"fp8_rowwise_{field}") for field in FrozenRowwiseFP8Linear._fields))


def _forward(self: LoraLinear, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
    adapter = _folded_adapter(self, x, args, kwargs)
    if adapter is None:
        return _peft_forward(self, x, *args, **kwargs)
    base = self.base_layer
    return _FoldedLoraLinear.apply(
        x,
        None if env_flag("HALO_LORA_FOLDED_SUMS") else x,
        base.weight,
        base.bias,
        self.lora_A[adapter].weight,
        self.lora_B[adapter].weight,
        self.scaling[adapter],
        _fp8_base_weight(base, x.numel() // x.shape[-1]),
    )


def patch_lora_linear_scaling() -> None:
    """Replace PEFT's LoRA ``Linear.forward`` with one that folds the scaling into the B GEMM where a call qualifies
    and runs PEFT's own forward anywhere else. Idempotent."""
    patch_layer_forward(LoraLinear, _forward)


def apply_frozen_lora_base_fp8(model: nn.Module) -> int:
    """Give every LoRA ``Linear`` over a frozen bf16 CUDA ``nn.Linear`` whose two widths reach ``FP8_MIN_FEATURES``
    two rowwise e4m3 copies of its base weight, held as the base layer's non-persistent buffers, which the folded call's
    base GEMM and input gradient read in place of the bf16 weight from ``FP8_MIN_ROWS_SM100`` rows on SM100 and at any
    row count on SM90; return how many layers. Raises off SM90 and SM100."""
    if not (is_hopper_gpu() or is_blackwell_gpu()):
        raise ValueError(
            "HALO_FROZEN_LORA_BASE_FP8 runs torch's rowwise FP8 GEMM, which needs SM90 or SM100. Unset it here."
        )
    min_rows = FP8_MIN_ROWS_SM100 if is_blackwell_gpu() else 0
    count = 0
    for layer in model.modules():
        if type(layer) is not LoraLinear or type(base := layer.base_layer) is not nn.Linear:
            continue
        weight = base.weight
        if (
            weight.requires_grad
            or weight.dtype != torch.bfloat16
            or not weight.is_cuda
            or min(weight.shape) < FP8_MIN_FEATURES
        ):
            continue
        fp8_weight = build_frozen_rowwise_fp8_linear(weight.detach())
        for field, tensor in zip(FrozenRowwiseFP8Linear._fields, fp8_weight, strict=True):
            base.register_buffer(f"fp8_rowwise_{field}", tensor, persistent=False)
        base.fp8_rowwise_min_rows = min_rows
        count += 1
    logger.info("HALO_FROZEN_LORA_BASE_FP8: %d frozen LoRA base layers run on rowwise e4m3 GEMMs", count)
    return count
