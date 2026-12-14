"""Tensors held as the call that made them: a producer registers a tensor with a recompute that returns it bit for bit
from inputs held anyway, and the reentrant checkpoint of an installed layer class, or a consumer that finds the
recompute, saves it in the tensor's place, so the tensor is freed after the forward and made again for the backward.
:data:`consumer_recomputes` switches the consumers' half off and counts the bytes they hold as a recompute."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch.utils.weak import WeakTensorKeyDictionary
from transformers.modeling_layers import GradientCheckpointingLayer

_SAVING_CALL_ATTR = "_halo_saves_recomputable_inputs"

_recomputes: WeakTensorKeyDictionary = WeakTensorKeyDictionary()


@dataclass
class ConsumerRecomputes:
    """Whether :func:`find_recompute` hands consumers their recompute, and the storage bytes consumers have taken as a
    recompute in place of the tensor, a running count a caller differences around a span of calls."""

    enabled: bool = True
    held_bytes: int = 0


consumer_recomputes = ConsumerRecomputes()


class _Recompute:
    __slots__ = ("call",)

    def __init__(self, call: Callable[[], torch.Tensor]):
        self.call = call


def _pack(tensor: torch.Tensor) -> torch.Tensor | _Recompute:
    recompute = _recomputes.get(tensor)
    return tensor if recompute is None else _Recompute(recompute)


def _unpack(saved: torch.Tensor | _Recompute) -> torch.Tensor:
    if isinstance(saved, _Recompute):
        with torch.no_grad():
            return saved.call()
    return saved


def register_recomputable_input(tensor: torch.Tensor, recompute: Callable[[], torch.Tensor]) -> None:
    """``recompute`` must return ``tensor``'s values bit for bit, from tensors that stay alive until the backward. The
    entry lives as long as ``tensor``."""
    _recomputes[tensor] = recompute


def find_recompute(tensor: torch.Tensor) -> Callable[[], torch.Tensor] | None:
    """The recompute registered for ``tensor``, for a consumer that holds it in the tensor's place, counted in
    :data:`consumer_recomputes`; None for a tensor no producer registered, or while consumer recomputes are off."""
    recompute = _recomputes.get(tensor) if consumer_recomputes.enabled else None
    if recompute is not None:
        consumer_recomputes.held_bytes += tensor.untyped_storage().nbytes()
    return recompute


def recomputable_input_bytes(tensor: torch.Tensor) -> int:
    """The storage bytes an installed layer's checkpoint frees by saving ``tensor`` as its recompute, 0 for a tensor no
    producer registered."""
    return tensor.untyped_storage().nbytes() if tensor in _recomputes else 0


def install_recomputed_input_saving(layer_class: type[GradientCheckpointingLayer]) -> None:
    """Around each call of ``layer_class`` that checkpoints, its checkpoint saves every registered input as that input's
    recompute. Idempotent. A non-reentrant checkpoint keeps its inputs in its own closure, so it holds them still. Raises
    on a class that defines its own ``__call__``, which this would replace."""
    own_call = layer_class.__dict__.get("__call__")
    if getattr(own_call, _SAVING_CALL_ATTR, False):
        return
    if own_call is not None:
        raise TypeError(
            f"{layer_class.__name__} defines its own __call__, which saving recomputable inputs would replace: wrap "
            f"that __call__ in a saved_tensors_hooks of halo.models.recomputed_inputs instead."
        )

    def __call__(self, *args, **kwargs):
        call = super(layer_class, self).__call__
        # GradientCheckpointingLayer's own condition: only a call that checkpoints saves its inputs.
        if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
            with torch.autograd.graph.saved_tensors_hooks(_pack, _unpack):
                return call(*args, **kwargs)
        return call(*args, **kwargs)

    setattr(__call__, _SAVING_CALL_ATTR, True)
    layer_class.__call__ = __call__
