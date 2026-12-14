"""Liger-backed cross-entropy scoped to ``transformers.loss.loss_utils``, the fused-loss forward every
toolkit causal-LM spec installs, and the fused head loss a caller scoring hidden states itself runs."""

from __future__ import annotations

import functools
import inspect
import sys
from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from liger_kernel.backends import Capability, dispatch, register_impl
from liger_kernel.ops.fused_linear_cross_entropy import LigerFusedLinearCrossEntropyFunction
from liger_kernel.transformers import LigerCrossEntropyLoss
from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy
from liger_kernel.transformers.model.loss_utils import unpack_cross_entropy_result
from liger_kernel.transformers.model.output_classes import LigerMoeCausalLMOutputWithPast
from torch.utils.weak import WeakTensorKeyDictionary
from transformers.loss import loss_utils

from halo.kernels.fp32_matmul import GEMM_ALIGNMENT
from halo.kernels.logprobs import LABEL_IGNORE_INDEX, chunked_token_sum, cross_entropy_sum, logit_chunk_rows
from halo.models.body_graph import run_body
from halo.models.head_transform import HeadTransform, resolve_head_transform, resolve_head_transform_spec
from halo.models.introspection.config_access import get_config_field
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.upstream.upstream_guard import resolve_cache_name, takes_legacy_cache_names

# Captured before any patch so the CPU / unsupported-kwarg fallback below cannot recurse.
_TORCH_CROSS_ENTROPY = F.cross_entropy
# Liger's per-chunk cross-entropy, which its fused loss runs through the implementation a caller names.
CHUNK_CROSS_ENTROPY_OP = "cross_entropy_loss_and_grad"
TRITON_CHUNK_CROSS_ENTROPY = "nvidia-triton"
# Liger's fused-loss options, in the order its autograd function takes them ahead of the chunk implementation.
FUSED_CROSS_ENTROPY_SIGNATURE = inspect.signature(liger_fused_linear_cross_entropy)
# The logit a column past the vocabulary cut scores: far below any logit, so Liger's kernel gives it a zero gradient
# (its softmax share underflows, and a softcap's own gradient, 1 - tanh², is zero on it), and finite, so no infinity
# reaches the softcap.
PADDED_COLUMN_LOGIT = -1.0e4
# The smallest softcap a head is aligned under: a column past the cut then scores -softcap, a softmax share under e^-20
# of a row's largest logit's once that logit is non-negative, below fp32's resolution.
ALIGNED_HEAD_MIN_SOFTCAP = 20.0

# Per frozen head, the version and storage of its weight last read and whether its rows past the kept ones were finite.
_finite_trailing_rows: WeakTensorKeyDictionary = WeakTensorKeyDictionary()


@functools.lru_cache(maxsize=1)
def _default_ce():
    return LigerCrossEntropyLoss(ignore_index=LABEL_IGNORE_INDEX, reduction="mean")


def liger_cross_entropy(
    input: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor | None = None,
    size_average: bool | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    reduce: bool | None = None,
    reduction: str = "mean",
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """Drop-in ``F.cross_entropy`` backed by Liger; CPU tensors and deprecated ``size_average``/``reduce`` stay on
    torch, as Liger is Triton/CUDA-only."""
    if not input.is_cuda or size_average is not None or reduce is not None:
        return _TORCH_CROSS_ENTROPY(
            input,
            target,
            weight=weight,
            size_average=size_average,
            ignore_index=ignore_index,
            reduce=reduce,
            reduction=reduction,
            label_smoothing=label_smoothing,
        )
    if weight is not None or (ignore_index, reduction, label_smoothing) != (LABEL_IGNORE_INDEX, "mean", 0.0):
        return LigerCrossEntropyLoss(
            weight=weight,
            ignore_index=ignore_index,
            reduction=reduction,
            label_smoothing=label_smoothing,
        )(input, target)
    return _default_ce()(input, target)


class _AttributeOverride:
    """Read-through view of a module with attributes replaced; writes reach the wrapped module, so a later writer
    through ``torch.nn`` (upstream Liger's appliers) mutates the real one."""

    def __init__(self, wrapped, **overrides):
        object.__setattr__(self, "_wrapped", wrapped)
        object.__setattr__(self, "_overrides", overrides)

    def __getattr__(self, name: str):
        overrides = self.__dict__["_overrides"]
        return overrides[name] if name in overrides else getattr(self.__dict__["_wrapped"], name)

    def __setattr__(self, name: str, value) -> None:
        setattr(self.__dict__["_wrapped"], name, value)


# ``loss_utils`` reaches cross-entropy only as ``nn.functional.cross_entropy``, so overriding its ``nn`` global
# redirects that call alone. Assigning ``torch.nn.functional.cross_entropy`` would swap the kernel process-wide,
# including CP's fp32 loss and any 3-D or soft-target call, which this replacement cannot serve.
_LOSS_UTILS_NN = _AttributeOverride(
    nn, functional=_AttributeOverride(nn.functional, cross_entropy=liger_cross_entropy)
)


def patch_loss_utils_cross_entropy() -> None:
    """Route ``transformers.loss.loss_utils``' cross-entropy through Liger. Idempotent."""
    loss_utils.nn = _LOSS_UTILS_NN


def _lends_trailing_rows(weight: torch.Tensor, kept: int, rows: int) -> bool:
    """Whether the head's own rows ``kept:rows`` can stand in for zero rows: it holds them, it is frozen, and they are
    finite, read on the host once per version and storage of the weight. A non-finite one would reach every hidden
    state's gradient through its column's zero gradient."""
    if rows > weight.shape[0] or weight.requires_grad:
        return False
    stamp = (weight._version, weight.data_ptr())
    checked = _finite_trailing_rows.get(weight)
    if checked is None or checked[0] != stamp:
        checked = _finite_trailing_rows[weight] = (stamp, bool(torch.isfinite(weight[kept:rows]).all()))
    return checked[1]


def _aligned_head(
    transform: HeadTransform, weight: torch.Tensor, bias: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor | None, int]:
    """The head rows the fused loss multiplies and how many leading ones it keeps: the vocabulary cut's kept rows,
    rounded up to a multiple of ``GEMM_ALIGNMENT`` where the softcap is absent or at least
    :data:`ALIGNED_HEAD_MIN_SOFTCAP`, since both head GEMMs run several times slower off it. The rows past the kept
    ones are the head's own where :func:`_lends_trailing_rows` allows, else zero rows, a copy that costs one pass over
    the head. :func:`_fused_linear_cross_entropy` scores their columns :data:`PADDED_COLUMN_LOGIT`, so neither reaches
    the loss or a gradient."""
    kept = transform.kept_rows(weight, None)[0].shape[0]
    softcap = transform.softcap
    aligned = softcap is None or softcap >= ALIGNED_HEAD_MIN_SOFTCAP
    rows = kept + -kept % GEMM_ALIGNMENT if aligned else kept
    if rows == weight.shape[0]:
        return weight, bias, kept
    if rows == kept or _lends_trailing_rows(weight, kept, rows):
        return weight[:rows], None if bias is None else bias[:rows], kept
    padding = rows - kept
    return (
        torch.cat([weight[:kept], weight.new_zeros(padding, weight.shape[1])]),
        None if bias is None else torch.cat([bias[:kept], bias.new_zeros(padding)]),
        kept,
    )


def _fused_operands(
    transform: HeadTransform, weight: torch.Tensor, bias: torch.Tensor | None, hidden: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, int]:
    """``(hidden, weight, bias, kept)`` under which :func:`_fused_linear_cross_entropy` over the first ``kept``
    columns, given ``transform.softcap``, scores ``transform.project``: both scales fold onto the hidden states
    (``(s·h) @ Wᵀ == s·(h @ Wᵀ)``, bit-exact in bf16 for a power-of-two scale), and the vocabulary cut keeps the head's
    leading rows (:func:`_aligned_head`). A logit scale needs a bias-free head."""
    weight, bias, kept = _aligned_head(transform, weight, bias)
    fused_hidden = transform.scale_hidden(hidden)
    if transform.logit_scale is not None:
        fused_hidden = fused_hidden * transform.logit_scale
    return fused_hidden, weight, bias, kept


def _kept_columns_cross_entropy(kept: int, logits: torch.Tensor, *args, mode: str | None = None):
    """Liger's Triton chunk cross-entropy, the kernel its fused loss runs inline when a caller names none, over every
    column of ``logits``, those from ``kept`` on set to :data:`PADDED_COLUMN_LOGIT` first, so the head rows behind them
    reach neither the loss, the argmax nor a gradient. Triton specializes a column count only on a multiple of 16, and
    the kernel ran 3.2 times slower over Inkling-2-Mini's 200,058 kept columns alone than over 200,064 on one H100."""
    logits[:, kept:].fill_(PADDED_COLUMN_LOGIT)
    return dispatch(CHUNK_CROSS_ENTROPY_OP, logits, *args, impl=TRITON_CHUNK_CROSS_ENTROPY, mode=mode)


@functools.cache
def _kept_columns_implementation(kept: int) -> str:
    """The name under which Liger's dispatcher runs :func:`_kept_columns_cross_entropy` keeping ``kept`` columns,
    ranked last, so a caller that names no implementation never gets it."""
    name = f"halo-kept{kept}"
    register_impl(
        CHUNK_CROSS_ENTROPY_OP,
        impl_name=name,
        capability=Capability(modules=["triton"]),
        modes=("default",),
        default_mode="default",
        preference_rank=sys.maxsize,
    )(functools.partial(_kept_columns_cross_entropy, kept))
    return name


def _fused_linear_cross_entropy(
    hidden: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor, bias: torch.Tensor | None, kept: int, **options
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Liger's fused linear cross-entropy over ``hidden @ weight.T``, its columns from ``kept`` on scoring
    :data:`PADDED_COLUMN_LOGIT` with a zero gradient: ``(loss, z_loss, token_accuracy, predicted_tokens)``.
    ``options`` are ``liger_fused_linear_cross_entropy``'s; the call is that functional's, naming the chunk
    implementation it never names where ``kept`` falls short of the rows."""
    arguments = FUSED_CROSS_ENTROPY_SIGNATURE.bind(hidden, weight, targets, bias, **options)
    arguments.apply_defaults()
    if kept < weight.shape[0] and arguments.arguments["label_smoothing"]:
        raise ValueError(
            f"label_smoothing spreads its mass over every column Liger's kernel scores, here the "
            f"{weight.shape[0] - kept} past the vocabulary cut at {kept} too. Pass label_smoothing=0, or set "
            f"fused_linear_cross_entropy: false so the eager loss smooths over the kept columns."
        )
    *leading, chunk_mem_const = arguments.arguments.values()
    implementation = None if kept == weight.shape[0] else _kept_columns_implementation(kept)
    return LigerFusedLinearCrossEntropyFunction.apply(*leading, implementation, None, chunk_mem_const)


def _supervised_targets(
    labels: torch.Tensor | None, shift_labels: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The flat next-token labels and the indices of the supervised ones, ``None`` when none is. Reads their count on
    the host, so the fused forward calls it ahead of the body: after the body the read would wait for the body's whole
    forward, then leave the GPU idle while the head's first kernels launch."""
    if shift_labels is None:
        shift_labels = F.pad(labels, (0, 1), value=LABEL_IGNORE_INDEX)[..., 1:]
    targets = shift_labels.reshape(-1)
    rows = (targets != LABEL_IGNORE_INDEX).nonzero().squeeze(1)
    return targets, rows if rows.numel() else None


def _scored_rows(
    hidden_states: torch.Tensor, targets: torch.Tensor, rows: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """The ``[rows, hidden]`` hidden states the fused loss scores and their labels: the supervised ``rows``, or all of
    them when none is. The fused loss sums and counts the supervised rows alone and gives an ignored row a zero
    gradient, so scoring these rows alone leaves the loss, the accuracy and the gradients as they were, up to rounding,
    and the head GEMMs skip the ignored rows."""
    hidden_states = hidden_states.reshape(-1, hidden_states.shape[-1])
    targets = targets.to(hidden_states.device)
    if rows is None:
        return hidden_states, targets
    rows = rows.to(hidden_states.device)
    return hidden_states.index_select(0, rows), targets.index_select(0, rows)


def _resolve_chunk_mem_const(hidden: torch.Tensor, weight: torch.Tensor) -> int:
    """Liger's ``chunk_mem_const`` that cuts the rows of ``hidden`` into chunks of about :func:`logit_chunk_rows`.
    Liger's own rule cuts every call into about ``vocab / hidden`` chunks whatever its row count, so a short batch runs
    dozens of chunks of a few rows, each reading the whole head twice."""
    vocab, width = weight.shape
    chunks = -(-(hidden.numel() // width) // logit_chunk_rows(vocab))
    return max(1, -(-vocab // (chunks * width)))


def _resolve_fused_scoring(model: nn.Module, skip_logits: bool | None, has_labels: bool) -> tuple[bool, HeadTransform]:
    """Whether a forward scores through the fused loss (unset, a training forward with labels does), and the family's
    head transform."""
    if skip_logits and not has_labels:
        raise ValueError("skip_logits is True, but labels and shift_labels are None")
    if skip_logits is None:
        skip_logits = model.training and has_labels
    return skip_logits, resolve_head_transform_spec(type(model)).transform(model.config)


def _resolve_router_logits_flag(model: nn.Module, explicit: bool | None, router_aux_loss_in_head: bool) -> bool | None:
    """The ``output_router_logits`` to forward as the family's head does: an explicit value as given, True where only
    the config asks, else ``None`` (the backbone resolves an omitted flag from the config)."""
    requested = explicit if explicit is not None else get_config_field(model.config, "output_router_logits", False)
    if requested and router_aux_loss_in_head:
        raise ValueError(
            f"Liger fused_linear_cross_entropy on {type(model).__name__} requires "
            f"output_router_logits=False: the fused loss replaces the lm_head projection the "
            f"family's own head runs before assembling a router aux loss, so nothing would add "
            f"that term to the objective. Use moe_balancing: bias_update (or none), or set "
            f"fused_linear_cross_entropy: false in liger_kernel_config."
        )
    if explicit is not None:
        return explicit
    return True if requested else None


def _fused_causal_lm_loss(
    model: nn.Module,
    transform,
    hidden_states: torch.Tensor,
    supervised: tuple[torch.Tensor, torch.Tensor | None],
    kwargs: dict,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The fused loss and token accuracy over the ``supervised`` rows (:func:`_supervised_targets`) of the hidden
    states under the family's head transform, as ``LigerForCausalLMLoss`` scores them: summed and divided by
    ``num_items_in_batch`` where the trainer passes it, as ``ForCausalLMLoss`` does (a mean would normalize per rank,
    scaling the loss by the world size), else their mean. ``kwargs`` reach the kernel where Liger's fused loss declares
    them and the call sets no value of its own, as the token accuracy TRL asks for under ``use_liger_kernel`` does."""
    if getattr(model.lm_head, "bias", None) is not None:
        raise ValueError(
            f"Liger fused_linear_cross_entropy computes logits from lm_head.weight alone, but "
            f"{type(model).__name__} carries an lm_head bias — the fused loss would silently "
            f"differ from the unfused one. Set fused_linear_cross_entropy: false for this "
            f"checkpoint."
        )
    hidden_states, targets = _scored_rows(hidden_states, *supervised)
    fused_hidden_states, weight, bias, kept = _fused_operands(transform, model.lm_head.weight, None, hidden_states)
    num_items_in_batch = kwargs.get("num_items_in_batch")
    options = {name: value for name, value in kwargs.items() if name in FUSED_CROSS_ENTROPY_SIGNATURE.parameters}
    options.update(
        ignore_index=LABEL_IGNORE_INDEX,
        reduction="mean" if num_items_in_batch is None else "sum",
        softcap=transform.softcap,
        chunk_mem_const=_resolve_chunk_mem_const(fused_hidden_states, weight),
    )
    result = _fused_linear_cross_entropy(fused_hidden_states, weight, targets, bias, kept, **options)
    loss, _, token_accuracy, _ = unpack_cross_entropy_result(result)
    if num_items_in_batch is not None:
        loss = loss / num_items_in_batch
    return loss, token_accuracy


def build_lce_forward(router_aux_loss_in_head: bool = False, fp32_logits: bool = False) -> Callable:
    """A fused-loss ``forward`` applying the family's head transform: the scales fold onto the hidden states, the
    vocabulary cut keeps the head's leading rows, and the softcap runs in Liger's kernel on the fp32 logits.
    ``router_aux_loss_in_head`` refuses ``output_router_logits``, since nothing would add that term to the
    objective. ``fp32_logits`` casts the logits of a forward that returns them before the logit scale and softcap, as
    the family's own head does. The backbone takes and returns the cache under the name its forward declares, since
    remote code keeps the legacy one."""

    @takes_legacy_cache_names
    def lce_forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        skip_logits: bool | None = None,
        **kwargs,
    ) -> LigerMoeCausalLMOutputWithPast:
        shift_labels = kwargs.pop("shift_labels", None)
        # From kwargs: `honors_router_logits_flag` looks for this parameter on the forward, and declaring it would
        # report that a family whose head lacks it honors the flag, moving its router balancing off `bias_update`.
        explicit_router_logits = kwargs.pop("output_router_logits", None)
        skip_logits, transform = _resolve_fused_scoring(
            self, skip_logits, labels is not None or shift_labels is not None
        )
        router_logits_flag = _resolve_router_logits_flag(self, explicit_router_logits, router_aux_loss_in_head)
        if router_logits_flag is not None:
            kwargs["output_router_logits"] = router_logits_flag

        supervised = _supervised_targets(labels, shift_labels) if skip_logits else None
        cache_name = resolve_cache_name(self.model.forward)
        body_kwargs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "inputs_embeds": inputs_embeds,
            "use_cache": use_cache,
            cache_name: cache,
            **kwargs,
        }
        last_hidden_state = run_body(self.model, **body_kwargs)
        outputs = None
        if last_hidden_state is None:
            outputs = self.model(**body_kwargs)
            last_hidden_state = outputs.last_hidden_state

        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        kept_hidden_states = last_hidden_state[:, slice_indices, :]
        logits = loss = token_accuracy = None
        if skip_logits:
            loss, token_accuracy = _fused_causal_lm_loss(self, transform, kept_hidden_states, supervised, kwargs)
        else:
            logits = transform.project(self.lm_head, kept_hidden_states, upcast=fp32_logits)
            if labels is not None or shift_labels is not None:
                loss = self.loss_function(
                    logits=logits, labels=labels, shift_labels=shift_labels, vocab_size=logits.shape[-1], **kwargs
                )

        # Liger's own output class: TRL reads token_accuracy off it whenever use_liger_kernel is on.
        return LigerMoeCausalLMOutputWithPast(
            loss=loss,
            aux_loss=None,
            token_accuracy=token_accuracy,
            logits=logits,
            cache=getattr(outputs, cache_name, None),
            hidden_states=getattr(outputs, "hidden_states", None),
            attentions=getattr(outputs, "attentions", None),
            router_logits=getattr(outputs, "router_logits", None),
        )

    return lce_forward


class FusedHeadLossUnavailable(ValueError):
    """Liger's fused linear cross-entropy cannot reproduce a model's head path; the message says why."""


def fused_head_ce_sum(
    head: nn.Linear,
    transform: HeadTransform,
    hidden: torch.Tensor,
    targets: torch.Tensor,
    *,
    frozen_head: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The fp32 cross-entropy summed over the rows of ``hidden`` under ``transform.project(head, hidden)``, and each
    supervised row's argmax (``-1`` when ignored), through Liger's fused linear cross-entropy: a loop over row chunks,
    each a head GEMM and a Triton cross-entropy kernel that writes the gradients in the forward, so no ``[N, V]`` logits
    plane exists. A logit scale needs a bias-free head; the softcap runs in the cross-entropy kernel. ``frozen_head``
    leaves the head out of the graph, as Liger keys the weight gradient on the weight's ``requires_grad``."""
    fused_hidden, weight, bias, kept = _fused_operands(transform, head.weight, head.bias, hidden)
    if frozen_head:
        weight, bias = weight.detach(), None if bias is None else bias.detach()
    loss, _, _, predicted_tokens = _fused_linear_cross_entropy(
        fused_hidden,
        weight,
        targets,
        bias,
        kept,
        ignore_index=LABEL_IGNORE_INDEX,
        reduction="sum",
        softcap=transform.softcap,
        accum_dtype=torch.float32,
        return_predicted_tokens=True,
        chunk_mem_const=_resolve_chunk_mem_const(fused_hidden, weight),
    )
    return loss, predicted_tokens


def fused_head_loss(model: nn.Module) -> Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """:func:`fused_head_ce_sum` bound to ``model``'s head. Raises :class:`FusedHeadLossUnavailable` on a PEFT tuner or
    a low-precision module on the output embedding, an unverifiable head path, or a logit scale over a biased head."""
    base = base_transformers_model(model)
    head = base.get_output_embeddings()
    if not isinstance(head, nn.Linear) or type(head).forward is not nn.Linear.forward:
        raise FusedHeadLossUnavailable(
            f"{type(base).__name__}'s output embedding is a {type(head).__name__}, not a plain nn.Linear"
        )
    if any(getattr(module, "base_layer", None) is head for module in base.modules()):
        raise FusedHeadLossUnavailable(
            f"a PEFT tuner wraps {type(base).__name__}'s output embedding, whose delta the kernel would drop"
        )
    try:
        transform = resolve_head_transform(base)
    except (TypeError, ValueError) as error:
        raise FusedHeadLossUnavailable(str(error)) from error
    if transform.logit_scale is not None and head.bias is not None:
        raise FusedHeadLossUnavailable(
            f"{type(base).__name__}'s logit scale multiplies a biased head, so it cannot fold onto the hidden states"
        )
    return functools.partial(fused_head_ce_sum, head, transform)


def head_token_ce_sum(model: nn.Module, *, fused: bool) -> Callable[..., torch.Tensor]:
    """``(hidden [N, H], targets [N], *, frozen_head) -> fp32 CE sum`` under ``model``'s head path, for hidden states
    the forward's own loss does not score: Liger's fused linear cross-entropy where ``fused`` and the rows sit on a GPU,
    else chunked fp32 logits, the fallback CP and PP use. An empty plane skips Liger, whose chunking divides by its
    length."""
    base = base_transformers_model(model)
    head = base.get_output_embeddings()
    transform = resolve_head_transform(base)
    chunk_rows = logit_chunk_rows(head.out_features)
    fused_loss = fused_head_loss(base) if fused else None

    def chunk_ce(frozen_head: bool, hidden: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        project = head
        if frozen_head:
            weight, bias = head.weight.detach(), None if head.bias is None else head.bias.detach()
            project = functools.partial(F.linear, weight=weight, bias=bias)
        return cross_entropy_sum(transform.project(project, hidden), targets)

    def score(hidden: torch.Tensor, targets: torch.Tensor, *, frozen_head: bool = False) -> torch.Tensor:
        if fused_loss is not None and hidden.is_cuda and targets.numel() > 0:
            return fused_loss(hidden, targets, frozen_head=frozen_head)[0]
        return chunked_token_sum(functools.partial(chunk_ce, frozen_head), hidden, targets, chunk_rows)

    return score
