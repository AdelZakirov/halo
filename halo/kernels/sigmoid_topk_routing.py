"""Sigmoid top-k routing in two Triton kernels: the router logits on bf16 tensor cores with fp32 accumulation, the
selection on the biased scores and the renormalized, scaled gate weights in one pass; the input gradient through the
selected experts' router rows only, since no other logit reaches a gate weight."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_ROUTE_ROWS, _ROUTE_DEPTH, _ROUTE_WARPS = 32, 128, 4
_BACKWARD_ROWS, _BACKWARD_WIDTH, _BACKWARD_WARPS = 16, 256, 4


@triton.jit(do_not_specialize=["rows"])
def _route_kernel(
    x_ptr,
    w_ptr,
    bias_ptr,
    index_ptr,
    weight_ptr,
    score_ptr,
    rows,
    scale,
    eps,
    HIDDEN: tl.constexpr,
    EXPERTS: tl.constexpr,
    EXPERTS_POW2: tl.constexpr,
    TOP_K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    ROWS: tl.constexpr,
    DEPTH: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    live = row < rows
    expert = tl.arange(0, EXPERTS_POW2)
    real = expert < EXPERTS
    logits = tl.zeros((ROWS, EXPERTS_POW2), dtype=tl.float32)
    for k0 in range(0, HIDDEN, DEPTH):
        k = k0 + tl.arange(0, DEPTH)
        inside = k < HIDDEN
        x = tl.load(x_ptr + row[:, None] * HIDDEN + k[None, :], mask=live[:, None] & inside[None, :], other=0.0)
        w = tl.load(w_ptr + expert[None, :] * HIDDEN + k[:, None], mask=real[None, :] & inside[:, None], other=0.0)
        logits = tl.dot(x, w, logits)
    scores = tl.sigmoid(logits)
    select = scores
    if HAS_BIAS:
        select = select + tl.load(bias_ptr + expert, mask=real, other=0.0).to(tl.float32)[None, :]
    select = tl.where(real[None, :], select, float("-inf"))
    slot = tl.arange(0, TOP_K)
    picks = tl.zeros((ROWS, TOP_K), dtype=tl.int64)
    picked = tl.zeros((ROWS, TOP_K), dtype=tl.float32)
    for j in tl.static_range(TOP_K):
        pick = tl.argmax(select, axis=1)
        hit = expert[None, :] == pick[:, None]
        picks = tl.where(slot[None, :] == j, pick.to(tl.int64)[:, None], picks)
        picked = tl.where(slot[None, :] == j, tl.sum(tl.where(hit, scores, 0.0), axis=1)[:, None], picked)
        select = tl.where(hit, float("-inf"), select)
    total = tl.sum(picked, axis=1) + eps
    out = row[:, None] * TOP_K + slot[None, :]
    tl.store(index_ptr + out, picks, mask=live[:, None])
    tl.store(score_ptr + out, picked, mask=live[:, None])
    tl.store(weight_ptr + out, picked / total[:, None] * scale, mask=live[:, None])


@triton.jit(do_not_specialize=["rows"])
def _route_backward_kernel(
    grad_ptr,
    score_ptr,
    index_ptr,
    w_ptr,
    dx_ptr,
    rows,
    scale,
    eps,
    HIDDEN: tl.constexpr,
    TOP_K: tl.constexpr,
    ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
):
    # The gate weight is scale * s_j / (S + eps) over the picked scores S, so the score gradient is
    # scale / (S + eps) * (g_j - <g, s> / (S + eps)), and the logit's is that times s_j * (1 - s_j).
    row = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    live = row < rows
    slot = tl.arange(0, TOP_K)
    at = row[:, None] * TOP_K + slot[None, :]
    score = tl.load(score_ptr + at, mask=live[:, None], other=0.0)
    grad = tl.load(grad_ptr + at, mask=live[:, None], other=0.0).to(tl.float32)
    picks = tl.load(index_ptr + at, mask=live[:, None], other=0)
    total = tl.sum(score, axis=1) + eps
    mean = tl.sum(grad * score, axis=1) / total
    logit_grad = (scale / total)[:, None] * (grad - mean[:, None]) * score * (1.0 - score)
    col = tl.program_id(1) * WIDTH + tl.arange(0, WIDTH)
    inside = col < HIDDEN
    dx = tl.zeros((ROWS, WIDTH), dtype=tl.float32)
    for j in tl.static_range(TOP_K):
        expert = tl.sum(tl.where(slot[None, :] == j, picks, 0), axis=1)
        coefficient = tl.sum(tl.where(slot[None, :] == j, logit_grad, 0.0), axis=1)
        w = tl.load(w_ptr + expert[:, None] * HIDDEN + col[None, :], mask=live[:, None] & inside[None, :], other=0.0)
        dx += coefficient[:, None] * w.to(tl.float32)
    tl.store(dx_ptr + row[:, None] * HIDDEN + col[None, :], dx, mask=live[:, None] & inside[None, :])


class _SigmoidTopKRoute(torch.autograd.Function):
    """Only the hidden states take a gradient: the router weight and the selection bias are frozen."""

    @staticmethod
    def forward(ctx, hidden, weight, bias, top_k: int, scale: float, eps: float):
        rows, width = hidden.shape
        experts = weight.shape[0]
        hidden, weight = hidden.contiguous(), weight.contiguous()
        indices = torch.empty((rows, top_k), dtype=torch.int64, device=hidden.device)
        weights = torch.empty((rows, top_k), dtype=torch.float32, device=hidden.device)
        scores = torch.empty_like(weights)
        _route_kernel[(triton.cdiv(rows, _ROUTE_ROWS),)](
            hidden,
            weight,
            weight if bias is None else bias,
            indices,
            weights,
            scores,
            rows,
            scale,
            eps,
            HIDDEN=width,
            EXPERTS=experts,
            EXPERTS_POW2=triton.next_power_of_2(experts),
            TOP_K=top_k,
            HAS_BIAS=bias is not None,
            ROWS=_ROUTE_ROWS,
            DEPTH=_ROUTE_DEPTH,
            num_warps=_ROUTE_WARPS,
        )
        ctx.save_for_backward(scores, indices, weight)
        ctx.scale, ctx.eps = scale, eps
        ctx.mark_non_differentiable(indices)
        ctx.set_materialize_grads(False)
        return indices, weights

    @staticmethod
    def backward(ctx, _index_grad, weight_grad):
        if weight_grad is None:
            return None, None, None, None, None, None
        scores, indices, weight = ctx.saved_tensors
        rows, top_k = scores.shape
        width = weight.shape[1]
        dx = torch.empty((rows, width), dtype=weight.dtype, device=weight.device)
        grid = (triton.cdiv(rows, _BACKWARD_ROWS), triton.cdiv(width, _BACKWARD_WIDTH))
        _route_backward_kernel[grid](
            weight_grad.contiguous(),
            scores,
            indices,
            weight,
            dx,
            rows,
            ctx.scale,
            ctx.eps,
            HIDDEN=width,
            TOP_K=top_k,
            ROWS=_BACKWARD_ROWS,
            WIDTH=_BACKWARD_WIDTH,
            num_warps=_BACKWARD_WARPS,
        )
        return dx, None, None, None, None, None


@torch.compiler.disable
def sigmoid_topk_route(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    selection_bias: torch.Tensor | None,
    top_k: int,
    scale: float,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(indices [T, top_k] int64, weights [T, top_k] fp32)`` of a sigmoid router with no group limit: select the
    ``top_k`` largest ``sigmoid(hidden @ weight.T) + selection_bias``, renormalize their unbiased scores to sum one
    (``eps`` added to the sum) and multiply by ``scale``. ``hidden`` ``[T, H]`` and ``weight`` ``[E, H]`` are bf16 on
    CUDA, ``top_k`` a power of two; the gradient reaches ``hidden`` alone, in its dtype. Raises on any other input."""
    if hidden.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16 or not hidden.is_cuda:
        raise ValueError(
            f"sigmoid_topk_route takes bf16 CUDA hidden states and router weight, got {hidden.dtype} on "
            f"{hidden.device} and {weight.dtype}"
        )
    if top_k & (top_k - 1) or top_k > weight.shape[0]:
        raise ValueError(
            f"sigmoid_topk_route takes a power-of-two top_k up to the {weight.shape[0]} experts, got {top_k}"
        )
    return _SigmoidTopKRoute.apply(hidden, weight, selection_bias, top_k, scale, eps)
