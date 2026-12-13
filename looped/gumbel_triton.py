"""Gumbel-max draws on the GPU in one pass: each program hashes the noise of a block of token ids in registers, adds it
to the row's logits and keeps the block's best, where `looped.generate.gumbel_noise` writes a [rows, vocab] int64
tensor a dozen times over. The hash is the same splitmix64 of (key, position, token id), bit for bit; the noise goes
through Triton's fp32 log, which may differ from torch's in the last bit."""

import torch
import triton
import triton.language as tl

_BLOCK = 4096


@triton.jit
def _block_best_kernel(
    logits_ptr,
    keys_ptr,
    positions_ptr,
    best_ptr,
    index_ptr,
    vocab,
    stride,
    blocks,
    key_step,
    position_step,
    mix_first,
    mix_second,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    block = tl.program_id(1)
    tokens = block * BLOCK + tl.arange(0, BLOCK)
    inside = tokens < vocab
    key = tl.load(keys_ptr + row).to(tl.uint64, bitcast=True)
    position = tl.load(positions_ptr + row).to(tl.uint64, bitcast=True)
    x = key * key_step.to(tl.uint64, bitcast=True) + position * position_step.to(tl.uint64, bitcast=True)
    x = x + tokens.to(tl.uint64)
    x = (x ^ (x >> 30)) * mix_first.to(tl.uint64, bitcast=True)
    x = (x ^ (x >> 27)) * mix_second.to(tl.uint64, bitcast=True)
    x = x ^ (x >> 31)
    uniform = ((x >> 41).to(tl.float32) + 0.5) * 1.1920928955078125e-07
    noise = -tl.log(-tl.log(uniform))
    logits = tl.load(logits_ptr + row * stride + tokens, mask=inside, other=0.0).to(tl.float32)
    value = tl.where(inside, logits + noise, float("-inf"))
    best, at = tl.max(value, axis=0, return_indices=True)
    tl.store(best_ptr + row * blocks + block, best)
    tl.store(index_ptr + row * blocks + block, block * BLOCK + at)


def gumbel_argmax(
    logits: torch.Tensor, keys: torch.Tensor, positions: torch.Tensor, constants: tuple[int, int, int, int]
) -> torch.Tensor:
    """argmax over the vocabulary of logits [rows, vocab] plus the hashed Gumbel noise of (keys, positions); `constants`
    are the hash's (key step, position step, first mix, second mix) as signed int64 values."""
    rows, vocab = logits.shape
    blocks = triton.cdiv(vocab, _BLOCK)
    best = torch.empty(rows, blocks, device=logits.device, dtype=torch.float32)
    index = torch.empty(rows, blocks, device=logits.device, dtype=torch.int32)
    _block_best_kernel[(rows, blocks)](
        logits, keys, positions, best, index, vocab, logits.stride(0), blocks, *constants, BLOCK=_BLOCK
    )
    return index.gather(1, best.argmax(-1, keepdim=True))[:, 0]
