"""The checks every looped model passes on one GPU: an untrained bridge keeps the stock logits bit for bit at one, two
and three passes, and greedy generation on 20 prompts token for token; with a bridge that moves the logits, a cached
decode sees what a full forward sees at two and three passes, within the stock model's own cached-versus-full gap at
the median position."""

import torch

from looped.model import LoopSpec, install_loop, set_loop_passes
from looped.response_format import render_prompt

QUESTIONS = [
    "What is 17 times 23?",
    "Simplify (x^2 - 9)/(x - 3).",
    "How many primes are there below 50?",
    "What is the derivative of x^3 sin x?",
    "Solve 2x + 7 = 31.",
    "What is the sum of the interior angles of a hexagon?",
    "Compute 2^10 - 10^2.",
    "What is the remainder when 1000 is divided by 7?",
    "Factor x^2 + 5x + 6.",
    "How many ways can 4 books be arranged on a shelf?",
    "What is the area of a circle of radius 3?",
    "Convert 0.375 to a fraction.",
    "What is the least common multiple of 12 and 18?",
    "Evaluate the integral of 2x from 0 to 3.",
    "What is log base 2 of 64?",
    "Name the capital of Australia.",
    "What is the next prime after 89?",
    "If a triangle has sides 3, 4 and 5, what is its area?",
    "What is 15% of 240?",
    "How many edges does a cube have?",
]
GREEDY_TOKENS = 48
# Decoded one token at a time from here (or from the end of the first prompt and its greedy answer, when later), past
# gpt-oss's 128-token sliding window.
CUT, DECODED = 96, 64
PASSES = (2, 3)


def _batch(tokenizer, device):
    prompts = [render_prompt(tokenizer, question) for question in QUESTIONS]
    width = max(len(prompt) for prompt in prompts)
    ids = torch.full((len(prompts), width), tokenizer.pad_token_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for row, prompt in enumerate(prompts):
        ids[row, width - len(prompt) :] = torch.tensor(prompt)
        mask[row, width - len(prompt) :] = 1
    return ids.to(device), mask.to(device)


def _cache_gaps(model, sequence) -> torch.Tensor:
    """Per decoded position, the largest |logit| difference between a full forward and a prefill of all but the last
    DECODED tokens then one-token decodes."""
    cut = sequence.shape[1] - DECODED
    full = model(sequence).logits[0, cut - 1 :].float()
    step = model(sequence[:, :cut], use_cache=True)
    cache, gaps = step.cache, [(step.logits[0, -1].float() - full[0]).abs().max()]
    for position in range(cut, sequence.shape[1]):
        step = model(sequence[:, position : position + 1], cache=cache, use_cache=True)
        gaps.append((step.logits[0, -1].float() - full[position - cut + 1]).abs().max())
    return torch.stack(gaps)


def check_loop(model, tokenizer, start: int, end: int) -> dict:
    """Runs every check on a loaded stock model, looping layers [start, end); returns the harness's checks and
    metrics."""
    ids, mask = _batch(tokenizer, model.device)
    settings = {
        "attention_mask": mask,
        "max_new_tokens": GREEDY_TOKENS,
        "do_sample": False,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": None,
    }
    stock_logits = model(ids, attention_mask=mask).logits
    stock_greedy = model.generate(ids, **settings)
    sequence = stock_greedy[:1, ids.shape[1] - int(mask[0].sum()) :]
    sequence = torch.cat(
        [
            sequence,
            model.generate(
                sequence,
                max_new_tokens=max(CUT, sequence.shape[1]) + DECODED - sequence.shape[1],
                do_sample=False,
                eos_token_id=None,
            )[:, sequence.shape[1] :],
        ],
        1,
    )
    stock_gaps = _cache_gaps(model, sequence)

    bridge = install_loop(model, LoopSpec(start=start, end=end, passes=1))
    checks = {}
    metrics = {
        "stock_cached_vs_full_median": stock_gaps.median().item(),
        "stock_cached_vs_full_max": stock_gaps.max().item(),
    }
    for passes in (1, *PASSES):
        set_loop_passes(model, passes)
        checks[f"untrained_logits_bitwise_T{passes}"] = torch.equal(
            model(ids, attention_mask=mask).logits, stock_logits
        )
    set_loop_passes(model, 3)
    checks["untrained_greedy_20_prompts_T3"] = torch.equal(model.generate(ids, **settings), stock_greedy)

    generator = torch.Generator(device=model.device).manual_seed(0)
    bridge.up.weight.normal_(std=0.02, generator=generator)
    bridge.pass_embedding.normal_(std=0.02, generator=generator)
    bridge.gate.fill_(0.5)
    for passes in PASSES:
        set_loop_passes(model, passes)
        moved = (model(ids, attention_mask=mask).logits.float() - stock_logits.float()).abs().max().item()
        gaps = _cache_gaps(model, sequence)
        metrics[f"trained_logit_shift_T{passes}"] = moved
        metrics[f"trained_cached_vs_full_median_T{passes}"] = gaps.median().item()
        metrics[f"trained_cached_vs_full_max_T{passes}"] = gaps.max().item()
        checks[f"trained_bridge_moves_logits_T{passes}"] = moved > 1.0
        # bf16 kernels over other shapes move a position's logits by a fraction of a unit, and a routing flip in one
        # layer by several, at a few positions; a pass reading another call's slot moves every position after it.
        checks[f"trained_cached_matches_full_T{passes}"] = bool(gaps.median() <= 2 * stock_gaps.median() + 0.1)
    return {"checks": checks, "metrics": metrics}
