"""A plain-torch stand-in for ``_fused_linear_cross_entropy``, whose Liger kernel is Triton-only. It binds its options
to Liger's own signature, so a keyword the kernel would refuse fails here too."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from halo.model_loading.liger.cross_entropy import FUSED_CROSS_ENTROPY_SIGNATURE, PADDED_COLUMN_LOGIT

# Liger options the stand-in leaves out of its arithmetic, at the values that keep them out of the kernel's.
_INERT_OPTIONS = (
    ("ce_weight", None),
    ("lse_square_scale", 0.0),
    ("label_smoothing", 0.0),
    ("return_z_loss", False),
    ("use_token_scaling", False),
)


def torch_fused_linear_cross_entropy(
    hidden: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor, bias: torch.Tensor | None, kept: int, **options
) -> tuple[torch.Tensor, None, torch.Tensor | None, torch.Tensor | None]:
    """``(loss, None, token_accuracy, predicted_tokens)`` over the fp32 logits, the columns from ``kept`` on set to
    ``PADDED_COLUMN_LOGIT``, as Liger's kernel scores them: softcapped in fp32, the accuracy over the supervised rows,
    an ignored row's argmax ``-1``."""
    arguments = FUSED_CROSS_ENTROPY_SIGNATURE.bind(hidden, weight, targets, bias, **options)
    arguments.apply_defaults()
    bound = arguments.arguments
    assert tuple((name, bound[name]) for name, _ in _INERT_OPTIONS) == _INERT_OPTIONS
    logits = F.linear(hidden, weight, bias).float()
    logits[:, kept:] = PADDED_COLUMN_LOGIT
    if bound["softcap"] is not None:
        logits = bound["softcap"] * torch.tanh(logits / bound["softcap"])
    ignore_index = bound["ignore_index"]
    loss = F.cross_entropy(logits, targets, ignore_index=ignore_index, reduction=bound["reduction"])
    supervised = targets != ignore_index
    predicted = torch.where(supervised, logits.argmax(dim=-1), -1)
    accuracy = None
    if bound["return_token_accuracy"]:
        accuracy = (predicted == targets).sum() / supervised.sum()
    return loss, None, accuracy, predicted if bound["return_predicted_tokens"] else None
