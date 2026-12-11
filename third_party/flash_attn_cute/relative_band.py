"""Halo's addition to the SM90 forward: the relative-logit band relative[q, q - k], 0 <= q - k < extent, which each
consumer warp stages for its 16 rows as 17 aligned 16-byte chunks per row with cp.async while the previous key tile
computes; and the key tiles of a query tile, from its first row's first key, since first never decreases along a row.
"""

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op

from third_party.flash_attn_cute import utils

BAND_ROWS = 16  # query rows of one consumer warp
BAND_CHUNKS = 17  # 16-byte chunks covering one row's 128 distances after the alignment skew
BAND_STRIDE = 144  # staged elements per row: 18 chunks, so the lane pair of a row writes 9 each
BAND_WARP_ELEMS = BAND_ROWS * BAND_STRIDE


@dsl_user_op
def cp_async_zfill_16(smem_addr: Int32, gmem_addr: Int64, src_bytes: Int32, *, loc=None, ip=None):
    """cp.async of 16 bytes that reads src_bytes of them and zero-fills the rest."""
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
            Int32(src_bytes).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.cg.shared.global [$0], [$1], 16, $2;",
        "r,l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@cute.jit
def load_band(
    sBand_warp: cute.Tensor,
    mRel: cute.Tensor,
    row0: Int32,
    n_block: Int32,
    lane: Int32,
    seqlen_q: Int32,
    tile_n: cutlass.Constexpr[int],
    extent: cutlass.Constexpr[int],
):
    """Issue one commit group staging the bias of rows row0..row0+15 for key tile n_block.

    Row r lands at sBand_warp[r * BAND_STRIDE + p], p = 0..135, holding distance a + p with
    a = q - n_block * tile_n - (tile_n - 1) - ((q + 1) & 7), a multiple of 8, so every chunk is
    16-byte aligned in both memories. Chunks outside 0 <= distance < extent are zero-filled.
    """
    r = lane // 2
    q = row0 + r
    a = q - n_block * tile_n - (tile_n - 1) - ((q + 1) & 7)
    q_safe = cutlass.min(q, seqlen_q - 1)
    row_addr = utils.elem_pointer(mRel, (q_safe, 0)).toint()
    smem_row = (sBand_warp.iterator + r * BAND_STRIDE).toint()
    for t in cutlass.range_constexpr(BAND_STRIDE // 16):
        chunk = lane % 2 + 2 * t
        start = a + 8 * chunk
        nbytes = Int32(0)
        src = row_addr
        if q < seqlen_q:
            if start >= 0:
                if start + 8 <= extent:
                    if const_expr(2 * t + 1 < BAND_CHUNKS):
                        nbytes = Int32(16)
                        src = row_addr + Int64(start * 2)
                    else:
                        if lane % 2 == 0:
                            nbytes = Int32(16)
                            src = row_addr + Int64(start * 2)
        cp_async_zfill_16(smem_row + chunk * 16, src, nbytes)
    cute.arch.cp_async_commit_group()


@cute.jit
def first_n_block(first_row: cute.Tensor, row: Int32, seqlen_q: Int32, tile_n: cutlass.Constexpr[int]) -> Int32:
    """The key tile holding the first key that query row (clamped to the sequence) reaches."""
    return first_row[cutlass.min(row, seqlen_q - 1)] // tile_n


@cute.jit
def first_unmasked_n_block(
    first_row: cute.Tensor, last_row: Int32, seqlen_q: Int32, tile_n: cutlass.Constexpr[int]
) -> Int32:
    """The first key tile every query up to last_row reaches whole: first keys never decrease."""
    return cute.ceil_div(first_row[cutlass.min(last_row, seqlen_q - 1)], tile_n)


@cute.jit
def add_band(acc_S: cute.Tensor, sBand_thr: cute.Tensor, inv_scale: Float32):
    """Wait for this warp's staged band and add it to the 64 x 128 accumulator of a warpgroup.

    acc_S holds value (row lane // 4 + 8 * h, column 8 * k + 2 * (lane % 4) + e) at index
    e + 2 * h + 4 * k, the SM90 GMMA accumulator order. sBand_thr starts at this thread's row and
    column origin, so every read below is a constant offset. acc_S is unscaled: the bias is
    divided by the softmax scale that the online softmax applies later.
    """
    cute.arch.cp_async_wait_group(0)
    cute.arch.sync_warp()
    for k in cutlass.range_constexpr(cute.size(acc_S) // 4):
        for h in cutlass.range_constexpr(2):
            for e in cutlass.range_constexpr(2):
                bias = Float32(sBand_thr[8 * h * BAND_STRIDE + 127 - 8 * k - e])
                acc_S[e + 2 * h + 4 * k] = acc_S[e + 2 * h + 4 * k] + bias * inv_scale
    cute.arch.sync_warp()
