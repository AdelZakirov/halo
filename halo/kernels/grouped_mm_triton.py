"""Halo's Triton grouped GEMM on Hopper under ``HALO_GROUPED_MM_TRITON``: ``[rows, K]`` rows stacked by group times
``[E, K, N]`` weights, tiled per group. Each program takes one column tile of the weights and a chunk of up to
``GROUPED_MM_TRITON_CHUNK_ROWS`` of one group's rows, found from ``offs`` on the device, so a group holding many times
the mean rows takes as many chunks as it needs rather than the one tile torch picks for the mean."""

import torch
import triton
import triton.language as tl
from cuda.bindings import driver as cuda_driver
from triton.tools.tensor_descriptor import TensorDescriptor

from halo.env import env_flag
from halo.hardware import is_hopper_gpu

# One MMA's tile: output columns, rows, reduction step; with its warps and pipeline stages, the fastest on
# Inkling-2-Mini's recorded routing at 1k and 2k tokens on one H200.
GROUPED_MM_TRITON_BLOCK_N = 128
GROUPED_MM_TRITON_BLOCK_ROWS = 64
GROUPED_MM_TRITON_BLOCK_K = 64
GROUPED_MM_TRITON_WARPS = 4
GROUPED_MM_TRITON_STAGES = 3
# Rows a program multiplies with each weight tile it reads: two row blocks. Each further chunk of a group reads its
# weight tiles again, from L2 at about 40% of the cost of the first read from HBM; a third block's buffers would leave
# room for one program per SM instead of two.
GROUPED_MM_TRITON_CHUNK_ROWS = 2 * GROUPED_MM_TRITON_BLOCK_ROWS


@triton.jit
def _store_rows(out_ptr, acc, row0, n0, group_end, N: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_ROWS: tl.constexpr):
    rows = row0 + tl.arange(0, BLOCK_ROWS)
    out = out_ptr + rows[:, None].to(tl.int64) * N + (n0 + tl.arange(0, BLOCK_N))[None, :]
    # Rows past the group's end belong to the next group (or are TMA's zero fill): never stored.
    tl.store(out, acc.to(out_ptr.dtype.element_ty), mask=(rows < group_end)[:, None])


@triton.jit
def _chunk_times_weight(
    rows_desc,
    weight_desc,
    out_ptr,
    group,
    row0,
    n0,
    group_end,
    WEIGHT_N_CONTIGUOUS: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_K: tl.constexpr,
    TWO_BLOCKS: tl.constexpr,
):
    """Rows ``[row0, row0 + BLOCK_ROWS)`` of one group, and the next ``BLOCK_ROWS`` with ``TWO_BLOCKS``, times output
    columns ``[n0, n0 + BLOCK_N)`` of its weights, each weight tile read once for both row blocks."""
    first = tl.zeros((BLOCK_ROWS, BLOCK_N), dtype=tl.float32)
    second = tl.zeros((BLOCK_ROWS, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        if WEIGHT_N_CONTIGUOUS:  # weights viewed [E * K, N]
            weight = weight_desc.load([group * K + k0, n0])
        else:  # weights viewed [E * N, K]
            weight = tl.trans(weight_desc.load([group * N + n0, k0]))
        first = tl.dot(rows_desc.load([row0, k0]), weight, first)
        if TWO_BLOCKS:
            second = tl.dot(rows_desc.load([row0 + BLOCK_ROWS, k0]), weight, second)
    _store_rows(out_ptr, first, row0, n0, group_end, N, BLOCK_N, BLOCK_ROWS)
    if TWO_BLOCKS:
        _store_rows(out_ptr, second, row0 + BLOCK_ROWS, n0, group_end, N, BLOCK_N, BLOCK_ROWS)


@triton.jit
def _grouped_mm_kernel(
    rows_desc,
    weight_desc,
    out_ptr,
    offs_ptr,
    WEIGHT_N_CONTIGUOUS: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    GROUPS: tl.constexpr,
    GROUPS_BLOCK: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Output columns ``[n0, n0 + BLOCK_N)`` of one chunk of up to two ``BLOCK_ROWS`` blocks of one group's rows.
    ``program_id(1)`` counts every group's chunks in group order; programs past the last chunk return. A chunk holding
    one block runs a loop of its own, so it costs no second MMA and no second row read."""
    chunk_rows: tl.constexpr = 2 * BLOCK_ROWS
    group_ids = tl.arange(0, GROUPS_BLOCK)
    real = group_ids < GROUPS
    ends = tl.load(offs_ptr + group_ids, mask=real, other=0)
    starts = tl.load(offs_ptr + group_ids - 1, mask=real & (group_ids >= 1), other=0)
    chunks = tl.where(real, (ends - starts + chunk_rows - 1) // chunk_rows, 0)
    chunks_through = tl.cumsum(chunks, axis=0)
    chunk = tl.program_id(1)
    if chunk >= tl.sum(chunks, axis=0):
        return
    group = tl.sum((chunks_through <= chunk).to(tl.int32), axis=0)
    mine = group_ids == group
    group_end = tl.sum(tl.where(mine, ends, 0), axis=0)
    row0 = tl.sum(tl.where(mine, starts + (chunk - chunks_through + chunks) * chunk_rows, 0), axis=0)
    n0 = tl.program_id(0) * BLOCK_N
    if group_end - row0 > BLOCK_ROWS:
        _chunk_times_weight(
            rows_desc,
            weight_desc,
            out_ptr,
            group,
            row0,
            n0,
            group_end,
            WEIGHT_N_CONTIGUOUS,
            K,
            N,
            BLOCK_N,
            BLOCK_ROWS,
            BLOCK_K,
            True,
        )
    else:
        _chunk_times_weight(
            rows_desc,
            weight_desc,
            out_ptr,
            group,
            row0,
            n0,
            group_end,
            WEIGHT_N_CONTIGUOUS,
            K,
            N,
            BLOCK_N,
            BLOCK_ROWS,
            BLOCK_K,
            False,
        )


def _weight_n_contiguous(mat_b: torch.Tensor) -> bool | None:
    """True for a contiguous ``[E, K, N]``, False for the transposed view of a contiguous ``[E, N, K]``, None for any
    other layout."""
    groups, k, n = mat_b.shape
    if mat_b.stride() == (k * n, n, 1):
        return True
    if mat_b.stride() == (k * n, 1, k):
        return False
    return None


def _check_driver(result: cuda_driver.CUresult) -> None:
    if result != cuda_driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(
            f"CUDA driver call failed with {result.name} while preparing the grouped GEMM's descriptors"
        )


def _ensure_current_context(device: torch.device) -> None:
    """Make ``device``'s primary context current on this thread, as Triton's launch does. Encoding a host TMA
    descriptor needs a current context, and autograd's device thread has none until some runtime call binds one."""
    result, context = cuda_driver.cuCtxGetCurrent()
    _check_driver(result)
    if int(context):
        return
    result, cu_device = cuda_driver.cuDeviceGet(device.index)
    _check_driver(result)
    result, context = cuda_driver.cuDevicePrimaryCtxRetain(cu_device)
    _check_driver(result)
    (result,) = cuda_driver.cuCtxSetCurrent(context)
    _check_driver(result)


def uses_grouped_mm_triton(mat_a: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor) -> bool:
    """Whether ``HALO_GROUPED_MM_TRITON`` is on and :func:`grouped_mm_triton` takes the operands: on a Hopper GPU, bf16
    ``[rows, K]`` rows with unit column stride and ``[E, K, N]`` weights contiguous or the transposed view of a
    contiguous ``[E, N, K]``, ``K`` and ``N`` multiples of the tile, one int32 end per group, and operands and offsets
    at 16-byte alignment."""
    if not env_flag("HALO_GROUPED_MM_TRITON") or mat_a.dim() != 2 or mat_b.dim() != 3 or not mat_a.is_cuda:
        return False
    rows, k = mat_a.shape
    groups, _, n = mat_b.shape
    return (
        is_hopper_gpu()
        and mat_a.dtype == mat_b.dtype == torch.bfloat16
        and offs.dtype == torch.int32
        and offs.shape == (groups,)
        and mat_b.shape[1] == k
        and rows > 0
        and groups <= 1024  # the group ends each program reads into registers
        and triton.cdiv(rows, GROUPED_MM_TRITON_CHUNK_ROWS) + groups < 2**16  # CUDA's limit on the grid's y dimension
        and k % GROUPED_MM_TRITON_BLOCK_K == 0
        and n % GROUPED_MM_TRITON_BLOCK_N == 0
        and mat_a.stride(1) == 1
        and mat_a.stride(0) % 8 == 0
        and mat_a.data_ptr() % 16 == 0
        and mat_b.data_ptr() % 16 == 0
        and offs.data_ptr() % 16 == 0  # Triton compiles a variant per pointer alignment
        and _weight_n_contiguous(mat_b) is not None
    )


def grouped_mm_triton(mat_a: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    """``F.grouped_mm(mat_a, mat_b, offs=offs)`` for operands :func:`uses_grouped_mm_triton` takes. Rows past
    ``offs[-1]`` are left unwritten, as torch leaves them."""
    rows, k = mat_a.shape
    groups, _, n = mat_b.shape
    n_contiguous = _weight_n_contiguous(mat_b)
    _ensure_current_context(mat_a.device)
    if n_contiguous:
        weight_desc = TensorDescriptor(
            mat_b, [groups * k, n], [n, 1], [GROUPED_MM_TRITON_BLOCK_K, GROUPED_MM_TRITON_BLOCK_N]
        )
    else:
        weight_desc = TensorDescriptor(
            mat_b, [groups * n, k], [k, 1], [GROUPED_MM_TRITON_BLOCK_N, GROUPED_MM_TRITON_BLOCK_K]
        )
    rows_desc = TensorDescriptor(
        mat_a, [rows, k], [mat_a.stride(0), 1], [GROUPED_MM_TRITON_BLOCK_ROWS, GROUPED_MM_TRITON_BLOCK_K]
    )
    out = torch.empty((rows, n), device=mat_a.device, dtype=mat_a.dtype)
    # Every group's chunks fit in ceil(rows / CHUNK_ROWS) plus one partial chunk per group.
    grid = (n // GROUPED_MM_TRITON_BLOCK_N, triton.cdiv(rows, GROUPED_MM_TRITON_CHUNK_ROWS) + groups)
    _grouped_mm_kernel[grid](
        rows_desc,
        weight_desc,
        out,
        offs,
        WEIGHT_N_CONTIGUOUS=n_contiguous,
        K=k,
        N=n,
        GROUPS=groups,
        GROUPS_BLOCK=triton.next_power_of_2(groups),
        BLOCK_N=GROUPED_MM_TRITON_BLOCK_N,
        BLOCK_ROWS=GROUPED_MM_TRITON_BLOCK_ROWS,
        BLOCK_K=GROUPED_MM_TRITON_BLOCK_K,
        num_warps=GROUPED_MM_TRITON_WARPS,
        num_stages=GROUPED_MM_TRITON_STAGES,
    )
    return out
