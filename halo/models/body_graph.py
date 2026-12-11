"""The decoder body's training forward and backward replayed from CUDA graphs under ``HALO_CUDA_GRAPH_BODY``: once a
run's input shape repeats, one capture replaces the thousands of kernel launches a step costs the host with two replays.
The head and its loss stay eager, since the fused cross-entropy reads its token count on the host."""

from __future__ import annotations

import functools
import logging
import weakref

import torch
from torch import nn

from halo.env import env_flag
from halo.models.gradient_checkpointing_plan import plan_layers
from halo.runtime.ranks import get_global_world_size

logger = logging.getLogger(__name__)

# Unchecked training calls run eagerly before the capture, compiling what the checkpointed calls never ran.
BODY_GRAPH_WARM_CALLS = 1

_graphs: weakref.WeakKeyDictionary[nn.Module, _BodyGraph] = weakref.WeakKeyDictionary()


def is_body_graph_enabled() -> bool:
    return env_flag("HALO_CUDA_GRAPH_BODY")


def _own_first_grad(param: nn.Parameter, grad: torch.Tensor) -> torch.Tensor:
    """A replay hands each parameter its gradient in a buffer the next replay overwrites, and autograd adopts an
    incoming gradient as ``.grad`` when the parameter holds none: the first takes a copy, so a later micro-batch adds
    to its own."""
    return grad.clone() if param.grad is None else grad


class _BodyCall(nn.Module):
    """The body called with its tensor inputs in a fixed order, returning the last hidden state: the shape
    ``make_graphed_callables`` captures, whose input surface is these tensors and the body's parameters."""

    def __init__(self, body: nn.Module, names: tuple[str, ...], constants: dict):
        super().__init__()
        self.body = body
        self.names = names
        self.constants = constants

    def forward(self, *tensors: torch.Tensor) -> torch.Tensor:
        return self.body(**dict(zip(self.names, tensors, strict=True)), **self.constants).last_hidden_state


class _BodyGraph:
    """One capture per body, of the first training signature seen :data:`BODY_GRAPH_WARM_CALLS` times in a row; any
    other call runs the body eagerly. A reentrant checkpoint hides the parameters from the captured backward, so a
    call with any decoder layer checkpointed runs eagerly too. A capture that runs out of memory leaves the body eager
    for the rest of the run."""

    def __init__(self, body: nn.Module) -> None:
        # The text decoder only: a composite's vision blocks keep their flags and never run in a text step.
        self.layers = plan_layers(body)
        self.signature = None
        self.repeats = 0
        self.graphed = None
        self.refused = False

    def __call__(self, body: nn.Module, kwargs: dict) -> torch.Tensor | None:
        """The last hidden state from the graph, or ``None`` when this call runs eagerly."""
        if self.refused or not (body.training and torch.is_grad_enabled()):
            return None
        if any(layer.gradient_checkpointing for layer in self.layers):
            self.repeats = 0
            return None
        # The body reads its padding mask and positions on the host each forward, which a capture refuses: the graph
        # takes rows with no positions of their own and no padding, an all-ones mask dropped as the body drops it.
        if kwargs.get("position_ids") is not None or kwargs.get("cache") is not None:
            return None
        mask = kwargs.get("attention_mask")
        if mask is not None:
            if not bool(mask.all()):
                return None
            kwargs = {**kwargs, "attention_mask": None}
        tensors = {name: value for name, value in kwargs.items() if isinstance(value, torch.Tensor)}
        constants = {name: value for name, value in kwargs.items() if name not in tensors}
        signature = (
            tuple((name, t.shape, t.dtype, t.requires_grad) for name, t in tensors.items()),
            tuple(sorted((name, repr(value)) for name, value in constants.items())),
        )
        if self.graphed is not None:
            return self.graphed(*tensors.values()) if signature == self.signature else None
        self.repeats = self.repeats + 1 if signature == self.signature else 1
        self.signature = signature
        if self.repeats <= BODY_GRAPH_WARM_CALLS:
            return None
        names = tuple(tensors)
        logger.info(
            f"Capturing the decoder body as a CUDA graph for inputs {signature[0]} and constants {signature[1]}"
        )
        # The positions the body would build, held for the graph's life: the convolution taps and attention bounds it
        # caches on them are built in the warm-up, outside the capture.
        first = next(iter(tensors.values()))
        positions = torch.arange(first.shape[1], device=first.device)[None]
        call = _BodyCall(body, names, {**constants, "position_ids": positions})
        static_inputs = tuple(t.detach().clone().requires_grad_(t.requires_grad) for t in tensors.values())
        try:
            self.graphed = torch.cuda.make_graphed_callables(call, static_inputs, num_warmup_iters=1)
        except torch.OutOfMemoryError as error:
            # The graph's pool holds the step's activations beside the eager allocator's: a run planned to the memory
            # budget may not fit both.
            self.refused = True
            del call, static_inputs
            torch.cuda.empty_cache()
            logger.warning(f"The decoder body runs eagerly: capturing it as a CUDA graph ran out of memory ({error})")
            return None
        for param in body.parameters():
            if param.requires_grad:
                param.register_hook(functools.partial(_own_first_grad, param))
        return self.graphed(*tensors.values())


def run_body(body: nn.Module, **kwargs) -> torch.Tensor | None:
    """The body's last hidden state replayed from its graph, or ``None`` when the caller runs the body itself. Raises in
    a run of several ranks, where a replay would skip the Python of FSDP2's hooks and of every collective."""
    if not is_body_graph_enabled():
        return None
    graph = _graphs.get(body)
    if graph is None:
        if get_global_world_size() > 1:
            raise ValueError(
                f"HALO_CUDA_GRAPH_BODY replays the decoder body without its Python, which the "
                f"{get_global_world_size()} ranks' collectives and FSDP2 hooks need. Unset it for a run of more than "
                f"one rank."
            )
        graph = _graphs[body] = _BodyGraph(body)
    return graph(body, kwargs)
