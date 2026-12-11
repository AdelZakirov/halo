#!/usr/bin/env python
"""Liger's fused head loss over a vocabulary cut: the head's rows past the kept ones, its own or zero rows, enter the
GEMMs but neither the loss, the argmax nor a gradient, bit for bit, and the kept columns score as plain fp32 torch
scores them, softcapped or not, for a frozen head and a trainable one."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.liger.cross_entropy import fused_head_ce_sum
from halo.models.head_transform import HeadTransform
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import cos_sim, max_abs_rel_err
from tests.common.rank_log import log

SEED = 0
ROWS, WIDTH = 512, 256
# Off a multiple of 8, as Inkling-2-Mini's 200,058 kept rows are; aligned, the loss multiplies 1008 rows.
KEPT = 1001
# A frozen head long enough to lend its own rows 1001-1007, and a trainable one that ends short of 1008.
FROZEN_HEAD_ROWS, TRAINABLE_HEAD_ROWS = 1024, 1005
# Far above every kept logit, so a lent row that reached the softmax or a gradient would dominate it.
LOUD_ROW = 4.0
SOFTCAPS = (None, 30.0)
# The same fp32 arithmetic in another reduction order: Liger sums per row in its kernel, torch in its own.
LOSS_RTOL = 1e-5
# The gradients pass through bf16 on both paths.
GRAD_RTOL, GRAD_COS_MIN = 2e-2, 0.9999
# Rows whose top two reference scores sit closer than this may break the tie either way.
ARGMAX_GAP = 1e-3


def _inputs(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device=device).manual_seed(SEED)
    hidden = torch.randn(ROWS, WIDTH, device=device, generator=generator, dtype=torch.bfloat16)
    targets = torch.randint(0, KEPT, (ROWS,), device=device, generator=generator)
    targets[::7] = LABEL_IGNORE_INDEX
    return hidden, targets


def _head(rows: int, device: torch.device, *, trainable: bool) -> nn.Linear:
    head = nn.Linear(WIDTH, rows, bias=False, device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        head.weight.normal_(std=0.5, generator=torch.Generator(device=device).manual_seed(SEED + 1))
    head.weight.requires_grad_(trainable)
    return head


def _fused(head: nn.Linear, softcap: float | None, hidden: torch.Tensor, targets: torch.Tensor) -> dict:
    hidden = hidden.detach().requires_grad_()
    loss, predicted = fused_head_ce_sum(head, HeadTransform(softcap=softcap, vocab_size=KEPT), hidden, targets)
    loss.backward()
    weight_grad = head.weight.grad
    head.weight.grad = None
    return {"loss": loss.detach(), "predicted": predicted, "hidden_grad": hidden.grad, "weight_grad": weight_grad}


def _reference(head: nn.Linear, softcap: float | None, hidden: torch.Tensor, targets: torch.Tensor) -> dict:
    """The kept columns of the bf16 logits, scored in fp32 by torch."""
    hidden = hidden.detach().requires_grad_()
    weight = head.weight.detach().requires_grad_(head.weight.requires_grad)
    logits = F.linear(hidden, weight)[:, :KEPT].float()
    if softcap is not None:
        logits = softcap * torch.tanh(logits / softcap)
    loss = F.cross_entropy(logits, targets, ignore_index=LABEL_IGNORE_INDEX, reduction="sum")
    loss.backward()
    top = logits.detach().topk(2, dim=-1)
    return {
        "loss": loss.detach(),
        "predicted": top.indices[:, 0],
        "decided": top.values[:, 0] - top.values[:, 1] > ARGMAX_GAP,
        "hidden_grad": hidden.grad,
        "weight_grad": weight.grad,
    }


def _check_lent_rows_never_reach_the_loss(softcap: float | None, device: torch.device) -> None:
    """A frozen head lends its own rows 1001-1007: loud ones score and train exactly as zero ones do."""
    hidden, targets = _inputs(device)
    quiet, loud = (_head(FROZEN_HEAD_ROWS, device, trainable=False) for _ in range(2))
    with torch.no_grad():
        quiet.weight[KEPT:] = 0.0
        loud.weight[KEPT:] = LOUD_ROW
    quiet_run, loud_run = _fused(quiet, softcap, hidden, targets), _fused(loud, softcap, hidden, targets)
    for name in ("loss", "predicted", "hidden_grad"):
        assert torch.equal(quiet_run[name], loud_run[name]), f"the lent rows moved the {name}"
    reference = _reference(loud, softcap, hidden, targets)
    unmasked = F.cross_entropy(
        F.linear(hidden, loud.weight).float(), targets, ignore_index=LABEL_IGNORE_INDEX, reduction="sum"
    )
    log(f"  softcap {softcap}: loss {loud_run['loss'].item():.6f}, with the lent rows scored {unmasked.item():.6f}")
    assert (unmasked - reference["loss"]).abs() > 1e-2 * reference["loss"], "the loud rows would change nothing"


def _check_kept_columns_score_as_torch(trainable: bool, softcap: float | None, device: torch.device) -> None:
    hidden, targets = _inputs(device)
    head = _head(TRAINABLE_HEAD_ROWS if trainable else FROZEN_HEAD_ROWS, device, trainable=trainable)
    fused, reference = _fused(head, softcap, hidden, targets), _reference(head, softcap, hidden, targets)
    gap = ((fused["loss"] - reference["loss"]).abs() / reference["loss"].abs()).item()
    log(f"  trainable {trainable}, softcap {softcap}: loss {fused['loss'].item():.6f}, relative gap {gap:.2e}")
    assert gap <= LOSS_RTOL, f"loss relative gap {gap:.2e} above {LOSS_RTOL}"
    supervised = targets != LABEL_IGNORE_INDEX
    decided = supervised & reference["decided"]
    assert torch.equal(fused["predicted"][decided], reference["predicted"][decided])
    assert (fused["predicted"][~supervised] == -1).all()
    grads = ("hidden_grad", "weight_grad") if trainable else ("hidden_grad",)
    for name in grads:
        error = max_abs_rel_err(fused[name], reference[name])
        similarity = cos_sim(fused[name], reference[name], label=name)
        assert error <= GRAD_RTOL and similarity >= GRAD_COS_MIN, f"{name}: error {error:.2e}, cos {similarity:.6f}"
    if trainable:
        assert not fused["weight_grad"][KEPT:].any(), "a row past the cut took a gradient"
    else:
        assert fused["weight_grad"] is None


@gpu_test_main(min_world_size=1, prefix="test_fused_head_kept_columns")
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    torch.cuda.set_device(ctx.device)
    for softcap in SOFTCAPS:
        record_check(
            checks,
            f"lent_rows_never_reach_the_loss[softcap={softcap}]",
            lambda softcap=softcap: _check_lent_rows_never_reach_the_loss(softcap, ctx.device),
        )
        for trainable in (False, True):
            record_check(
                checks,
                f"kept_columns_score_as_torch[trainable={trainable},softcap={softcap}]",
                lambda softcap=softcap, trainable=trainable: _check_kept_columns_score_as_torch(
                    trainable, softcap, ctx.device
                ),
            )
    return {"checks": checks}


if __name__ == "__main__":
    run()
