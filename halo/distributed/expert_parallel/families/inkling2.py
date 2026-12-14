"""EP layers for Inkling 2 (Thinking Machines): sigmoid-routed fused experts, softcapped SwiGLU, no shared expert;
and Inkling-2-Mini, whose MoE block is a copy of Inkling 2's."""

from __future__ import annotations

import functools

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.distributed.expert_parallel.moe_layer.frozen_banks import EPFrozenBankMixin
from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.kernels.lowp.frozen_expert_fp8 import FrozenFP8Experts, build_frozen_fp8_weight
from halo.kernels.sigmoid_topk_routing import sigmoid_topk_route
from halo.kernels.softcapped_swiglu import softcapped_swiglu
from halo.models.families.inkling2_compiled import (
    uses_inkling2_router_kernel,
    uses_inkling2_swiglu_routing_gradient,
)
from halo.models.moe.family_specs import INKLING2, INKLING2_LOOP

# The fused expert parameters the FP8 path casts, in its operand order.
_FP8_EXPERT_WEIGHTS = ("gate_up_proj", "down_proj")


def _host_expert_weights(host: dict[str, torch.Tensor], module, state_dict, prefix, local_metadata) -> None:
    """The exact bf16 experts a layer on FP8 keeps on the host, in place of its freed parameters."""
    for name, weight in host.items():
        state_dict[prefix + name] = weight


def _refuse_trained_fp8_experts(module, args) -> None:
    trained = [name for name in _FP8_EXPERT_WEIGHTS if getattr(module, name).requires_grad]
    if trained:
        raise ValueError(
            f"HALO_FROZEN_EXPERTS_FP8 runs frozen experts, but {type(module).__name__} trains {trained}. Unset it, or "
            f"freeze the experts (a LoRA run that adapts no expert projection)."
        )


class EPInkling2MoELayer(EPFrozenBankMixin, EPGroupLimitedMoELayerBase):
    """``Inkling2TopKRouter`` selects top-k on ``sigmoid(logits)`` plus ``e_score_correction_bias``, renormalizes the
    unbiased scores and scales them by ``route_scale``: the group-limited template at one group. The expert activation
    takes gate and up together, so it is latched as the combine. Experts are bf16 parameters, or, under
    ``frozen_quantized_experts``, frozen banks in the release's NVFP4/MXFP8 layout."""

    HF_MODULE_NAMES = ("Inkling2SparseMoeBlock",)
    FAMILY = INKLING2
    _SHARED_EXPERT_REQUIRED = False
    # The router has no group limiting and always renormalizes; ``routed_scaling_factor`` stays required.
    _OPTIONAL_ROUTING_KNOBS = ("n_group", "num_group", "topk_group", "norm_topk_prob")
    SUPPORTS_FROZEN_FP8_EXPERTS = True

    def _router_logits(self, flat: torch.Tensor) -> torch.Tensor:
        """In fp32, as the upstream router; the weight is upcast too, since a loader may have cast it to the run
        dtype."""
        with torch.amp.autocast("cuda", enabled=False):
            return F.linear(self._router_input(flat).float(), self.gate.weight.float())

    def _route_hidden_states(self, flat: torch.Tensor, **kwargs) -> tuple[torch.Tensor, torch.Tensor]:
        """Under ``HALO_INKLING2_ROUTER_KERNEL`` the route of :func:`sigmoid_topk_route`: the logits on bf16 tensor
        cores with fp32 accumulation, which moves them by rounding, and the input gradient through the selected
        experts' rows alone. Raises where that route would leave out part of this layer's own."""
        if not uses_inkling2_router_kernel():
            return super()._route_hidden_states(flat, **kwargs)
        weight = self.gate.weight
        target = self._native_balancing_target()
        reasons = {
            "routing replay armed": self._forced_topk_indices is not None,
            "a transient balancing bias": self._transient_balancing_bias(flat) is not None,
            "no e_score_correction_bias": target is None,
            "group-limited routing": self.n_group > 1,
            "unnormalized top-k weights": not self.norm_topk_prob,
            "a trained router": weight.requires_grad,
            "a router or input other than bf16 on CUDA": (
                weight.dtype != torch.bfloat16 or flat.dtype != torch.bfloat16 or not flat.is_cuda
            ),
        }
        refused = [reason for reason, applies in reasons.items() if applies]
        if refused:
            raise ValueError(
                f"HALO_INKLING2_ROUTER_KERNEL routes a frozen bf16 router with its correction bias, but "
                f"{type(self).__name__} has {', '.join(refused)}. Unset it for this run."
            )
        return sigmoid_topk_route(
            flat, weight, getattr(*target), self.top_k, self.routed_scaling_factor, self._TOPK_WEIGHT_NORM_EPS
        )

    def apply_frozen_fp8_experts(self) -> None:
        """Run the experts on :func:`~halo.kernels.lowp.frozen_expert_fp8.frozen_fp8_expert_ffn`: each weight cast to
        e4m3 once for the run, its storage on the GPU freed and an exact copy kept on the host for the state dict.
        Raises unless the experts are fused bf16 parameters of one rank on SM100 with no adapter, low-precision spec
        or bank; the first forward raises if one takes a gradient. Idempotent."""
        if self.has_frozen_fp8_experts:
            return
        weights = [self._parameters.get(name) for name in _FP8_EXPERT_WEIGHTS]
        reasons = {
            "ep_size or expert_tp_size above 1": self.ep_size > 1 or self.expert_tp_size > 1,
            "the per-expert loop": not self._use_grouped_mm,
            "frozen quantized banks": self.has_frozen_banks,
            "a lowp_precision spec": self._lowp is not None,
            "expert LoRA": bool(self._expert_lora_attrs),
            "experts other than bf16 CUDA parameters on SM100": any(
                w is None
                or w.dtype != torch.bfloat16
                or not w.is_cuda
                or torch.cuda.get_device_capability(w.device)[0] != 10
                for w in weights
            ),
        }
        refused = [reason for reason, applies in reasons.items() if applies]
        if refused:
            raise ValueError(
                f"HALO_FROZEN_EXPERTS_FP8 runs bf16 fused experts of one rank on SM100, but {type(self).__name__} has "
                f"{', '.join(refused)}. Unset it for this run."
            )
        gate_up, down = weights
        self._frozen_fp8_experts = FrozenFP8Experts(
            build_frozen_fp8_weight(gate_up),
            build_frozen_fp8_weight(down),
            self.act_fn.gate_softcap.softcap,
            self.act_fn.up_softcap.softcap,
        )
        host = {name: w.detach().to("cpu") for name, w in zip(_FP8_EXPERT_WEIGHTS, weights, strict=True)}
        for w in weights:
            w.untyped_storage().resize_(0)
        self.register_state_dict_post_hook(functools.partial(_host_expert_weights, host))
        self.register_forward_pre_hook(_refuse_trained_fp8_experts)

    def _adopt_expert_compute(self, original_layer: nn.Module, experts: nn.Module) -> None:
        """``Inkling2SoftcappedSwiGLU(gate, up)`` is the whole combine. The latch takes the bound ``forward``: assigning
        the module would register it as a submodule and leave the class-level ``None`` latch in place. Under
        ``HALO_INKLING2_SWIGLU_ROUTING_GRADIENT`` the SwiGLU kernel also returns the routing weights' gradient, which
        divides by each weight: the router's are positive, sigmoid scores renormalized and scaled."""
        self.act_fn = experts.act_fn
        self._fused_glu_mul = experts.act_fn.forward
        if uses_inkling2_swiglu_routing_gradient():
            self._routing_gradient_combine = functools.partial(
                softcapped_swiglu,
                gate_softcap=experts.act_fn.gate_softcap.softcap,
                up_softcap=experts.act_fn.up_softcap.softcap,
            )


class EPInkling2LoopMoELayer(EPInkling2MoELayer):
    """Inkling-2-Mini's ``Inkling2LoopSparseMoeBlock``, a copy of Inkling 2's block. A looped layer's block runs once
    per pass, each call its own dispatch and combine, and under gradient checkpointing its own frame, which the
    recompute replays."""

    HF_MODULE_NAMES = ("Inkling2LoopSparseMoeBlock",)
    FAMILY = INKLING2_LOOP
