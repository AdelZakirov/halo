"""Triton kernels for Inkling 2's attention residual: each position's queries attend over its finished blocks and its
partial block, unweighted-RMS-normed, as fp64 sums rounded once to fp32 on a GPU that runs fp64 at full rate, as fp32
sums elsewhere. One warp runs one position, forward and backward, with no atomic, so a run repeats bit for bit; the
width, block and query counts are compile-time."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.libdevice import exp, rsqrt

# Bytes of one position's [blocks, queries, columns] tile of sums: a wider tile spills, a narrower one loops longer.
_FORWARD_TILE_BYTES = 32768
_BACKWARD_TILE_BYTES = 16384
# Positions whose stack, in the sums' dtype, one step of the query gradient holds at once.
_QUERY_GRAD_ROWS = 1024
# A warp spread over the blocks reduces across lanes it shares with the columns, several times slower.
_WARPS = 1
_TRITON_DTYPES = {
    torch.float64: tl.float64,
    torch.float32: tl.float32,
    torch.bfloat16: tl.bfloat16,
    torch.float16: tl.float16,
}
# The most queries whose gradients the backward reads from tensors of their own.
SPLIT_GRADIENT_QUERIES = 3
# GPUs that run fp64 at half the fp32 rate (A100, H100/H200, B200). Elsewhere fp64 runs at 1/64 of the fp32 rate or
# slower (B300's SM103 at about 1/60) and these sums would bound the step, so they run in fp32, upstream's precision.
_FULL_RATE_FP64 = frozenset({(8, 0), (9, 0), (10, 0)})


@triton.jit
def _stack_tile(
    blocks_ptr, partial_ptr, row, cols, in_col, lanes, blocks_row_stride, blocks_stride, partial_row_stride,
    BLOCKS: tl.constexpr, SUM_DTYPE: tl.constexpr,
):  # fmt: skip
    """``[B_PAD, BLOCK]`` in ``SUM_DTYPE``: lane ``b`` below ``BLOCKS - 1`` reads finished block ``b``, lane
    ``BLOCKS - 1`` the partial block, the others zeros."""
    finished = (lanes[:, None] < BLOCKS - 1) & in_col[None, :]
    offsets = row * blocks_row_stride + lanes[:, None] * blocks_stride + cols[None, :]
    x = tl.load(blocks_ptr + offsets, mask=finished, other=0.0).to(SUM_DTYPE)
    partial = tl.load(partial_ptr + row * partial_row_stride + cols, mask=in_col, other=0.0).to(SUM_DTYPE)
    return tl.where(lanes[:, None] == BLOCKS - 1, partial[None, :], x)


@triton.jit
def _row(ptr, base, cols, in_col, SUM_DTYPE: tl.constexpr):
    return tl.load(ptr + base + cols, mask=in_col, other=0.0).to(SUM_DTYPE)


@triton.jit
def _query_grad_row(
    grad_ptr, grad1_ptr, grad2_ptr, grad_row_stride, row, query: tl.constexpr, cols, in_col, HIDDEN: tl.constexpr,
    QUERIES: tl.constexpr, SPLIT_GRAD: tl.constexpr, SUM_DTYPE: tl.constexpr,
):  # fmt: skip
    """Query ``query``'s output gradient at ``row``: from ``[rows, QUERIES, HIDDEN]`` at ``grad_ptr``, or with
    ``SPLIT_GRAD`` from that query's own ``[rows, HIDDEN]`` tensor, its rows ``grad_row_stride`` apart."""
    if SPLIT_GRAD:
        if query == 0:
            return _row(grad_ptr, row * grad_row_stride, cols, in_col, SUM_DTYPE)
        elif query == 1:
            return _row(grad1_ptr, row * grad_row_stride, cols, in_col, SUM_DTYPE)
        else:
            return _row(grad2_ptr, row * grad_row_stride, cols, in_col, SUM_DTYPE)
    return _row(grad_ptr, (row * QUERIES + query) * HIDDEN, cols, in_col, SUM_DTYPE)


@triton.jit
def _column(values, qlanes, query):
    return tl.sum(tl.where(qlanes[None, :] == query, values, 0.0), axis=1)


@triton.jit
def _softmax_weights(
    squares, dots, lanes, HIDDEN: tl.constexpr, BLOCKS: tl.constexpr, EPS: tl.constexpr, SCALE: tl.constexpr,
    SUM_DTYPE: tl.constexpr,
):  # fmt: skip
    """The blocks' ``rsqrt(mean(x^2) + eps)`` and each query's softmax over the blocks; ``tl.full`` keeps fp64
    constants, which a bare float argument would round to fp32."""
    rstd = rsqrt(squares / tl.full([], HIDDEN, SUM_DTYPE) + tl.full([], EPS, SUM_DTYPE))
    scores = rstd[:, None] * dots * tl.full([], SCALE, SUM_DTYPE)
    scores = tl.where(lanes[:, None] < BLOCKS, scores, float("-inf"))
    scores = exp(scores - tl.max(scores, axis=0)[None, :])
    return rstd, scores / tl.sum(scores, axis=0)[None, :]


@triton.jit
def _forward_kernel(
    blocks_ptr, partial_ptr, queries_ptr, out_ptr, blocks_row_stride, blocks_stride, partial_row_stride,
    HIDDEN: tl.constexpr, BLOCKS: tl.constexpr, QUERIES: tl.constexpr, B_PAD: tl.constexpr, Q_PAD: tl.constexpr,
    BLOCK: tl.constexpr, EPS: tl.constexpr, SCALE: tl.constexpr, SUM_DTYPE: tl.constexpr,
):  # fmt: skip
    row = tl.program_id(0).to(tl.int64)
    lanes = tl.arange(0, B_PAD)
    qlanes = tl.arange(0, Q_PAD)
    squares = tl.zeros((B_PAD,), SUM_DTYPE)
    dots = tl.zeros((B_PAD, Q_PAD), SUM_DTYPE)
    for start in range(0, HIDDEN, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < HIDDEN
        x = _stack_tile(
            blocks_ptr, partial_ptr, row, cols, in_col, lanes, blocks_row_stride, blocks_stride, partial_row_stride,
            BLOCKS, SUM_DTYPE,
        )  # fmt: skip
        squares += tl.sum(x * x, axis=1)
        for query in tl.static_range(QUERIES):
            dot = tl.sum(x * _row(queries_ptr, query * HIDDEN, cols, in_col, SUM_DTYPE)[None, :], axis=1)
            dots += tl.where(qlanes[None, :] == query, dot[:, None], 0.0)
    rstd, weights = _softmax_weights(squares, dots, lanes, HIDDEN, BLOCKS, EPS, SCALE, SUM_DTYPE)
    mix = weights * rstd[:, None]
    for start in range(0, HIDDEN, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < HIDDEN
        x = _stack_tile(
            blocks_ptr, partial_ptr, row, cols, in_col, lanes, blocks_row_stride, blocks_stride, partial_row_stride,
            BLOCKS, SUM_DTYPE,
        )  # fmt: skip
        for query in tl.static_range(QUERIES):
            out = tl.sum(_column(mix, qlanes, query)[:, None] * x, axis=0)
            tl.store(out_ptr + (row * QUERIES + query) * HIDDEN + cols, out.to(tl.float32), mask=in_col)


@triton.jit
def _backward_kernel(
    blocks_ptr, partial_ptr, queries_ptr, grad_ptr, grad1_ptr, grad2_ptr, dblocks_ptr, dpartial_ptr, score_ptr,
    blocks_row_stride, blocks_stride, partial_row_stride, grad_row_stride, HIDDEN: tl.constexpr, BLOCKS: tl.constexpr,
    QUERIES: tl.constexpr, B_PAD: tl.constexpr, Q_PAD: tl.constexpr, BLOCK: tl.constexpr, EPS: tl.constexpr,
    SCALE: tl.constexpr, SUM_DTYPE: tl.constexpr, STACK_DTYPE: tl.constexpr, BLOCK_GRAD: tl.constexpr,
    PARTIAL_GRAD: tl.constexpr, QUERY_GRAD: tl.constexpr, SPLIT_GRAD: tl.constexpr,
):  # fmt: skip
    # With x_n = r x, r = rsqrt(mean(x^2) + eps), out_q = sum_b w_bq x_n,b and w_q = softmax_b(s * x_n,b . q_q):
    # dx_b = r (sum_q w_bq g_q + s ds_bq q_q) - (r^3 / H) x_b sum_q (w_bq g_q . x_b + s ds_bq q_q . x_b).
    row = tl.program_id(0).to(tl.int64)
    lanes = tl.arange(0, B_PAD)
    qlanes = tl.arange(0, Q_PAD)
    squares = tl.zeros((B_PAD,), SUM_DTYPE)
    query_dots = tl.zeros((B_PAD, Q_PAD), SUM_DTYPE)
    grad_dots = tl.zeros((B_PAD, Q_PAD), SUM_DTYPE)
    for start in range(0, HIDDEN, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < HIDDEN
        x = _stack_tile(
            blocks_ptr, partial_ptr, row, cols, in_col, lanes, blocks_row_stride, blocks_stride, partial_row_stride,
            BLOCKS, SUM_DTYPE,
        )  # fmt: skip
        squares += tl.sum(x * x, axis=1)
        for query in tl.static_range(QUERIES):
            dot = tl.sum(x * _row(queries_ptr, query * HIDDEN, cols, in_col, SUM_DTYPE)[None, :], axis=1)
            query_dots += tl.where(qlanes[None, :] == query, dot[:, None], 0.0)
            grad = _query_grad_row(
                grad_ptr, grad1_ptr, grad2_ptr, grad_row_stride, row, query, cols, in_col, HIDDEN, QUERIES,
                SPLIT_GRAD, SUM_DTYPE,
            )  # fmt: skip
            dot = tl.sum(x * grad[None, :], axis=1)
            grad_dots += tl.where(qlanes[None, :] == query, dot[:, None], 0.0)
    rstd, weights = _softmax_weights(squares, query_dots, lanes, HIDDEN, BLOCKS, EPS, SCALE, SUM_DTYPE)
    weight_grad = rstd[:, None] * grad_dots
    score_grad = weights * (weight_grad - tl.sum(weights * weight_grad, axis=0)[None, :])
    scale = tl.full([], SCALE, SUM_DTYPE)
    normed_dot = tl.sum(weights * grad_dots + scale * score_grad * query_dots, axis=1)
    norm_coefficient = rstd * rstd * rstd * normed_dot / tl.full([], HIDDEN, SUM_DTYPE)
    mix = weights * rstd[:, None]
    score = scale * score_grad * rstd[:, None]
    if QUERY_GRAD:
        in_score = (lanes[:, None] < BLOCKS) & (qlanes[None, :] < QUERIES)
        score_offsets = row * BLOCKS * QUERIES + lanes[:, None] * QUERIES + qlanes[None, :]
        tl.store(score_ptr + score_offsets, score, mask=in_score)
    for start in range(0, HIDDEN, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < HIDDEN
        x = _stack_tile(
            blocks_ptr, partial_ptr, row, cols, in_col, lanes, blocks_row_stride, blocks_stride, partial_row_stride,
            BLOCKS, SUM_DTYPE,
        )  # fmt: skip
        dx = tl.zeros((B_PAD, BLOCK), SUM_DTYPE)
        for query in tl.static_range(QUERIES):
            grad = _query_grad_row(
                grad_ptr, grad1_ptr, grad2_ptr, grad_row_stride, row, query, cols, in_col, HIDDEN, QUERIES,
                SPLIT_GRAD, SUM_DTYPE,
            )  # fmt: skip
            q = _row(queries_ptr, query * HIDDEN, cols, in_col, SUM_DTYPE)
            dx += _column(mix, qlanes, query)[:, None] * grad[None, :]
            dx += _column(score, qlanes, query)[:, None] * q[None, :]
        # Through the stack's dtype, as autograd rounds the gradient of a concatenation it promoted.
        dx = (dx - norm_coefficient[:, None] * x).to(STACK_DTYPE)
        if BLOCK_GRAD:
            offsets = (row * (BLOCKS - 1) + lanes[:, None]) * HIDDEN + cols[None, :]
            in_block = (lanes[:, None] < BLOCKS - 1) & in_col[None, :]
            tl.store(dblocks_ptr + offsets, dx.to(dblocks_ptr.dtype.element_ty), mask=in_block)
        if PARTIAL_GRAD:
            partial_dx = tl.sum(tl.where(lanes[:, None] == BLOCKS - 1, dx, 0.0), axis=0)
            tl.store(dpartial_ptr + row * HIDDEN + cols, partial_dx.to(dpartial_ptr.dtype.element_ty), mask=in_col)


def _sum_dtype(device: torch.device) -> torch.dtype:
    return torch.float64 if torch.cuda.get_device_capability(device) in _FULL_RATE_FP64 else torch.float32


def _shape_meta(blocks: int, queries: int, hidden: int, eps: float, tile_bytes: int, sum_dtype: torch.dtype) -> dict:
    # A single lane runs several times slower, so two lanes is the least.
    b_pad, q_pad = max(2, triton.next_power_of_2(blocks)), triton.next_power_of_2(queries)
    tile = tile_bytes // sum_dtype.itemsize
    block = min(triton.next_power_of_2(hidden), max(32, tile // (b_pad * q_pad)))
    return {"HIDDEN": hidden, "BLOCKS": blocks, "QUERIES": queries, "B_PAD": b_pad, "Q_PAD": q_pad, "BLOCK": block,
            "EPS": eps, "SCALE": hidden**-0.5, "SUM_DTYPE": _TRITON_DTYPES[sum_dtype]}  # fmt: skip


def _query_gradient(score: torch.Tensor, blocks: torch.Tensor, partial: torch.Tensor) -> torch.Tensor:
    """``sum over positions and blocks of score[n, b, q] * x[n, b]`` in ``score``'s dtype, a fixed order of GEMMs."""
    grad = torch.zeros(score.shape[-1], blocks.shape[-1], device=blocks.device, dtype=score.dtype)
    for start in range(0, blocks.shape[0], _QUERY_GRAD_ROWS):
        stop = start + _QUERY_GRAD_ROWS
        stacked = torch.cat([blocks[start:stop].to(score.dtype), partial[start:stop, None].to(score.dtype)], dim=1)
        grad += score[start:stop].flatten(0, 1).T @ stacked.flatten(0, 1)
    return grad


def _attend_forward(ctx, block_states, partial_block_states, queries, eps) -> torch.Tensor:
    """The fp32 ``[rows, queries, hidden]`` output, with ``ctx`` set up for :func:`_attend_backward`."""
    hidden, finished = block_states.shape[-1], block_states.shape[-2]
    lead = block_states.shape[:-2]
    rows = math.prod(lead)
    blocks = block_states.reshape(rows, finished, hidden)
    partial = partial_block_states.reshape(rows, hidden)
    blocks = blocks if blocks.stride(-1) == 1 else blocks.contiguous()
    partial = partial if partial.stride(-1) == 1 else partial.contiguous()
    queries = queries.contiguous()
    out = torch.empty(rows, queries.shape[0], hidden, device=blocks.device, dtype=torch.float32)
    sum_dtype = _sum_dtype(blocks.device)
    meta = _shape_meta(finished + 1, queries.shape[0], hidden, eps, _FORWARD_TILE_BYTES, sum_dtype)
    _forward_kernel[(rows,)](
        blocks, partial, queries, out, blocks.stride(0), blocks.stride(1), partial.stride(0), num_warps=_WARPS,
        **meta,
    )  # fmt: skip
    ctx.save_for_backward(blocks, partial, queries)
    ctx.meta = _shape_meta(finished + 1, queries.shape[0], hidden, eps, _BACKWARD_TILE_BYTES, sum_dtype)
    ctx.sum_dtype = sum_dtype
    ctx.shapes = (block_states.shape, partial_block_states.shape)
    ctx.lead = lead
    return out


def _attend_backward(ctx, grads: tuple[torch.Tensor, ...], grad_row_stride: int, split: bool) -> tuple:
    """The inputs' gradients from the output gradient: ``grads`` holds the ``[rows, queries, hidden]`` gradient, or
    with ``split`` each query's ``[rows, hidden]`` gradient, its rows ``grad_row_stride`` apart."""
    blocks, partial, queries = ctx.saved_tensors
    block_shape, partial_shape = ctx.shapes
    need_blocks, need_partial, need_queries = ctx.needs_input_grad[:3]
    rows, finished, hidden = blocks.shape
    dblocks = blocks.new_empty((rows if need_blocks else 0, finished, hidden))
    dpartial = partial.new_empty((rows if need_partial else 0, hidden))
    score = blocks.new_empty((rows if need_queries else 0, finished + 1, queries.shape[0]), dtype=ctx.sum_dtype)
    stack_dtype = _TRITON_DTYPES[torch.promote_types(blocks.dtype, partial.dtype)]
    padded = (*grads, *(grads[0],) * (SPLIT_GRADIENT_QUERIES - len(grads)))
    _backward_kernel[(rows,)](
        blocks, partial, queries, *padded[:SPLIT_GRADIENT_QUERIES], dblocks, dpartial, score, blocks.stride(0),
        blocks.stride(1), partial.stride(0), grad_row_stride, STACK_DTYPE=stack_dtype, BLOCK_GRAD=need_blocks,
        PARTIAL_GRAD=need_partial, QUERY_GRAD=need_queries, SPLIT_GRAD=split, num_warps=_WARPS, **ctx.meta,
    )  # fmt: skip
    dqueries = _query_gradient(score, blocks, partial).to(queries.dtype) if need_queries else None
    return (
        dblocks.view(block_shape) if need_blocks else None,
        dpartial.view(partial_shape) if need_partial else None,
        dqueries,
        None,
    )


class _AttendOverBlocks(torch.autograd.Function):
    @staticmethod
    def forward(ctx, block_states, partial_block_states, queries, eps):
        out = _attend_forward(ctx, block_states, partial_block_states, queries, eps)
        return out.view(*ctx.lead, queries.shape[0], block_states.shape[-1])

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        return _attend_backward(ctx, (grad_out.contiguous(),), 0, False)


class _AttendOverBlocksPerQuery(torch.autograd.Function):
    @staticmethod
    def forward(ctx, block_states, partial_block_states, queries, eps):
        out = _attend_forward(ctx, block_states, partial_block_states, queries, eps)
        return tuple(column.view(*ctx.lead, block_states.shape[-1]) for column in out.unbind(1))

    @staticmethod
    @once_differentiable
    def backward(ctx, *grads):
        hidden = ctx.saved_tensors[0].shape[-1]
        rows = [grad.reshape(-1, hidden) for grad in grads]
        stride = rows[0].stride(0)
        if any(row.stride() != (stride, 1) for row in rows):
            rows = [row.contiguous() for row in rows]
            stride = hidden
        return _attend_backward(ctx, tuple(rows), stride, True)


def attend_over_blocks(
    block_states: torch.Tensor, partial_block_states: torch.Tensor, queries: torch.Tensor, eps: float
) -> torch.Tensor:
    """``[..., queries, hidden]`` fp32 on CUDA: the ``[queries, hidden]`` queries attend over the ``[..., blocks,
    hidden]`` finished blocks and the ``[..., hidden]`` partial block, each unweighted-RMS-normed with ``eps``, scored at
    ``hidden ** -0.5`` and mixed by its softmax over the blocks, every step in fp64 on a GPU that runs it at full rate,
    else in fp32, and the result and each gradient rounded once (a gradient through the blocks' and partial block's
    promoted dtype, as autograd rounds it)."""
    return _AttendOverBlocks.apply(block_states, partial_block_states, queries, eps)


def attend_over_blocks_per_query(
    block_states: torch.Tensor, partial_block_states: torch.Tensor, queries: torch.Tensor, eps: float
) -> tuple[torch.Tensor, ...]:
    """:func:`attend_over_blocks` unbound over its queries, bit for bit forward and backward: one ``[..., hidden]``
    output per query, whose gradients the backward reads where they arrive instead of stacking them into a copy. Takes
    from two to ``SPLIT_GRADIENT_QUERIES`` queries."""
    if not 2 <= queries.shape[0] <= SPLIT_GRADIENT_QUERIES:
        raise ValueError(
            f"attend_over_blocks_per_query takes 2 to {SPLIT_GRADIENT_QUERIES} queries, got {queries.shape[0]}; "
            "call attend_over_blocks and unbind its output."
        )
    return _AttendOverBlocksPerQuery.apply(block_states, partial_block_states, queries, eps)
