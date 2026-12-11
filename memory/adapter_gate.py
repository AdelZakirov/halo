"""A per-token gate on a model's LoRA deltas, opened by the memory layer: each token's attention LoRA (PEFT) and native
expert LoRA deltas are scaled by the gate the memory layer gave that token at its latest call in the forward, and by
zero before its first (by one with open_before), so a token whose gate is closed runs on the base weights. The gate
reaches the adapters detached: it learns from the memory's read, which it also scales, not through the adapters. With
hard the adapters take the gate as 1 above `threshold` (one half) and 0 below it: a gate that is small but not zero
still passes a small gradient, which Adam scales up to full steps, so the adapters grow until the small gate times
their delta moves the model."""

import torch
from peft.tuners.lora import LoraLayer
from torch import nn

from halo.distributed.expert_parallel.moe_layer.expert_lora import expert_lora_layers
from halo.models.gradient_checkpointing import active_recompute_scope, in_backward_pass


class _RowScale(nn.Module):
    """Stands in an expert layer's LoRA dropout slot, which only the adapters' input passes through, and scales each
    expert row by its token's gate while a routed compute has set `scale`."""

    def __init__(self):
        super().__init__()
        self.scale: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.scale is None:  # the layer's kernel warm-up, outside any routed compute
            return x
        if self.scale.shape[0] != x.shape[0]:
            raise RuntimeError(
                f"The expert LoRA input has {x.shape[0]} rows and the gate {self.scale.shape[0]}: the gate follows the "
                "grouped compute's sorted rows, and this call took another path."
            )
        return x * self.scale[:, None].to(x.dtype)


class AdapterGate:
    """Holds the gate of the forward under way ([batch, tokens], set by the memory layer) and scales every LoRA delta of
    `model` by it, and the deltas before the memory layer's first call by zero, or leaves them whole with open_before.
    A gradient-checkpoint recompute reads the gate its first pass read, from Halo's recompute scope."""

    def __init__(self, model: nn.Module, text_model: nn.Module, open_before: bool = False, hard: bool = False):
        self.current: torch.Tensor | None = None
        self.open_before, self.hard, self.threshold = open_before, hard, 0.5
        self.drawn = False  # the adapters take a draw of 0 or 1 with the gate as the chance of 1 (a gate policy)
        lora_outputs = [
            adapter
            for module in model.modules()
            if isinstance(module, LoraLayer)
            for adapter in module.lora_B.values()
        ]
        experts = [layer for _, layer in expert_lora_layers(model)]
        if not lora_outputs and not experts:
            raise ValueError(
                "A gated memory scales the model's LoRA adapters, and the model has none: load the run's adapters "
                "unmerged (a merged save folds them into the base weights, where no gate reaches them)."
            )
        for adapter in lora_outputs:
            adapter.register_forward_hook(self._scale_adapter)
        for layer in experts:
            self.gate_experts(layer)
        text_model.register_forward_pre_hook(self._start)

    def set(self, gate: torch.Tensor) -> None:
        """The gate [batch, tokens] that the adapters after the memory layer's call read: drawn as 0 or 1 with the gate
        as the chance of 1 while `drawn`, else rounded at `threshold` with hard."""
        gate = gate.detach()
        if self.drawn:
            self.current = torch.bernoulli(gate)
        else:
            self.current = (gate > self.threshold).to(gate.dtype) if self.hard else gate

    def gate_experts(self, layer: nn.Module) -> None:
        """Scales the expert LoRA rows of an EP layer at one rank with grouped GEMMs by their tokens' gates."""
        if layer.ep_size > 1 or not layer._use_grouped_mm:
            raise ValueError(
                f"{type(layer).__name__} at ep_size {layer.ep_size} with use_grouped_mm={layer._use_grouped_mm}: the "
                "gate follows the rows of the grouped compute at one rank, where they are the tokens themselves."
            )
        if not isinstance(layer.expert_lora_dropout, nn.Identity):
            raise ValueError("The expert LoRA gate takes the dropout slot: set lora_dropout to 0.")
        rows = _RowScale()
        layer.expert_lora_dropout = rows
        sort, compute = layer._sort_tokens_for_grouped_mm, layer._compute_experts

        def gated_sort(tokens, experts, weights, *, recv_counts):
            result = sort(tokens, experts, weights, recv_counts=recv_counts)
            gate = self._gate(layer)
            if gate is None:
                flat = tokens.new_full((tokens.shape[0],), float(self.open_before), dtype=torch.float32)
            else:
                flat = gate.reshape(-1)
            if flat.shape[0] != tokens.shape[0]:
                raise RuntimeError(f"{tokens.shape[0]} expert tokens and a gate of {tuple(gate.shape)}")
            rows.scale = flat[result[2]]  # sorted_token_idx: each sorted row's token
            return result

        def gated_compute(*args, **kwargs):
            try:
                return compute(*args, **kwargs)
            finally:
                rows.scale = None

        layer._sort_tokens_for_grouped_mm = gated_sort
        layer._compute_experts = gated_compute

    def _start(self, module: nn.Module, args: tuple) -> None:
        self.current = None

    def _gate(self, owner: object) -> torch.Tensor | None:
        scope = active_recompute_scope()
        if scope is None:
            if in_backward_pass():
                raise RuntimeError(
                    "A checkpoint recompute ran outside Halo's recompute scope, so it would read the gate of a later "
                    "forward: enable gradient checkpointing through Halo's scoped enable."
                )
            return self.current
        slot = scope.slot(owner, "memory_gate")
        if not scope.is_recompute:
            slot["gate"] = self.current
        return slot["gate"]

    def _scale_adapter(self, module: nn.Module, inputs: tuple, output: torch.Tensor) -> torch.Tensor:
        gate = self._gate(module)
        if gate is None:
            return output if self.open_before else torch.zeros_like(output)
        if output.shape[:2] == gate.shape:
            return output * gate[..., None].to(output.dtype)
        if output.shape[0] == gate.numel():
            return output * gate.reshape(-1, *[1] * (output.dim() - 1)).to(output.dtype)
        raise RuntimeError(
            f"A LoRA output of shape {tuple(output.shape)} and a gate of {tuple(gate.shape)}: the gate scales "
            "[batch, tokens, ...] or [batch * tokens, ...] outputs of the forward that set it."
        )
