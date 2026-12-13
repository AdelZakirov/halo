"""Batched sampling from a GPT-OSS, looped or stock, on one GPU with the KV cache, under a reasoning budget: once a
response has written `budget` tokens without opening its final answer, it is given the harmony tokens that close its
analysis and open the answer. Sampling is temperature-1 Gumbel-max over noise hashed from (row key, response position,
token id), so two models given the same keys draw the same noise and part only where their logits do, and a run
continued from a cut prefix draws what a run made at that budget would have drawn."""

import logging
import time
from dataclasses import dataclass, field

import torch
from transformers.cache_utils import DynamicCache, DynamicLayer

from looped.gumbel_triton import gumbel_argmax
from looped.response_format import ResponseFormat

logger = logging.getLogger(__name__)

_GROWTH = 256


def _signed(value: int) -> int:
    return value - (1 << 64) if value >= 1 << 63 else value


_MIX = (_signed(0xBF58476D1CE4E5B9), _signed(0x94D049BB133111EB))
_KEY_STEP, _POSITION_STEP = _signed(0x9E3779B97F4A7C15), _signed(0xD1B54A32D192ED03)


def _shift_right(x: torch.Tensor, bits: int) -> torch.Tensor:
    return (x >> bits) & ((1 << (64 - bits)) - 1)


def gumbel_noise(keys: torch.Tensor, positions: torch.Tensor, vocab: int) -> torch.Tensor:
    """Gumbel(0, 1) noise [rows, vocab] in fp32 from splitmix64 of (key, position, token id): a pure function of its
    inputs, whatever the batch around a row."""
    tokens = torch.arange(vocab, device=keys.device, dtype=torch.int64)
    x = (keys * _KEY_STEP + positions * _POSITION_STEP)[:, None] + tokens[None]
    x = (x ^ _shift_right(x, 30)) * _MIX[0]
    x = (x ^ _shift_right(x, 27)) * _MIX[1]
    x = x ^ _shift_right(x, 31)
    # 23 bits keep k + 0.5 exact in fp32 and the uniform below 1; at 24 bits the top value rounds to 1, whose noise is
    # +inf, and over a 201k vocabulary that hands about one draw in 80 to a uniformly random token.
    uniform = (_shift_right(x, 41).to(torch.float32) + 0.5) * 2.0**-23
    return -torch.log(-torch.log(uniform))


def draw(logits: torch.Tensor, keys: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """Gumbel-max token ids for logits [rows, vocab]: one fused pass on the GPU, `gumbel_noise` elsewhere."""
    if logits.is_cuda:
        return gumbel_argmax(logits, keys, positions, (_KEY_STEP, _POSITION_STEP, *_MIX))
    return (logits + gumbel_noise(keys, positions, logits.shape[-1])).argmax(-1)


class _GrowingLayer(DynamicLayer):
    """A full-attention cache layer that writes each step into spare capacity, grown `_GROWTH` positions at a time,
    where DynamicLayer concatenates its whole cache every step; `keys` and `values` are views of the filled part."""

    def __init__(self, layer: DynamicLayer):
        super().__init__()
        self.__dict__.update(layer.__dict__)
        self._storage = (self.keys, self.values)

    def update(self, key_states, value_states, *args, **kwargs):
        length, new = self.keys.shape[-2], key_states.shape[-2]
        if length + new > self._storage[0].shape[-2]:
            grown = []
            for held in self._storage:
                buffer = held.new_empty((*held.shape[:-2], length + new + _GROWTH, held.shape[-1]))
                buffer[..., :length, :] = held[..., :length, :]
                grown.append(buffer)
            self._storage = tuple(grown)
        for buffer, part in zip(self._storage, (key_states, value_states), strict=True):
            buffer[..., length : length + new, :] = part
        self.keys, self.values = (buffer[..., : length + new, :] for buffer in self._storage)
        return self.keys, self.values

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        length = self.keys.shape[-2]
        self._storage = tuple(buffer[indices] for buffer in self._storage)
        self.keys, self.values = (buffer[..., :length, :] for buffer in self._storage)


def _grow_in_place(cache: DynamicCache) -> None:
    """Turns every filled full-attention layer of `cache` into a _GrowingLayer; sliding layers keep only their window."""
    for slot, layer in enumerate(cache.layers):
        if type(layer) is DynamicLayer and layer.is_initialized:
            cache.layers[slot] = _GrowingLayer(layer)


@dataclass
class Job:
    """One response to write after `prefix`, which holds the prompt and `offset` response tokens already written (a
    continuation past a forced answer carries the cut reasoning and the forcing tokens, with `answer_open`). `budget`
    is the reasoning length at which the answer is forced (None: never), `answer_cap` the answer's length limit and
    `max_new` the limit on everything this job writes. Filled in: `tokens`, `reasoning` (tokens before the answer
    opened, or the budget when forced), `forced`, and `finished` (the answer ended with a stop token)."""

    prefix: list[int]
    key: int
    budget: int | None = None
    answer_cap: int = 1024
    max_new: int = 8192
    offset: int = 0
    answer_open: bool = False
    tokens: list[int] = field(default_factory=list)
    reasoning: int | None = None
    forced: bool = False
    finished: bool = False


class _Row:
    def __init__(self, job: Job, marks: ResponseFormat):
        self.job, self.marks = job, marks
        self.answer_open = job.answer_open
        self.answer_tokens = 0
        self.queue: list[int] = []
        self.done = False

    def next_forced(self) -> int | None:
        return self.queue.pop(0) if self.queue else None

    def take(self, token: int) -> None:
        job, marks = self.job, self.marks
        job.tokens.append(token)
        if self.answer_open:
            self.answer_tokens += 1
            if token in marks.stops:
                job.finished = self.done = True
            elif self.answer_tokens >= job.answer_cap:
                self.done = True
        elif not self.queue and tuple(job.tokens[-len(marks.final_opening) :]) == marks.final_opening:
            self.answer_open = True
            if not job.forced:
                job.reasoning = len(job.tokens)
        elif token in marks.stops:  # a response that ends before any answer
            self.done = True
        elif not self.queue and job.budget is not None and len(job.tokens) >= job.budget:
            job.forced, job.reasoning = True, len(job.tokens)
            self.queue = list(marks.forced_answer)
        if len(job.tokens) >= job.max_new:
            self.done = True


def _batches(lengths: list[int], batch_size: int, batch_tokens: int | None) -> list[list[int]]:
    """Splits positions 0..n-1, in order, into runs of at most `batch_size` and, with `batch_tokens`, at most that
    many rows times the run's longest length."""
    groups, current, longest = [], [], 0
    for at, length in enumerate(lengths):
        wider = max(longest, length)
        if current and (len(current) >= batch_size or (batch_tokens and (len(current) + 1) * wider > batch_tokens)):
            groups.append(current)
            current, wider = [], length
        current.append(at)
        longest = wider
    if current:
        groups.append(current)
    return groups


def _forward(model, ids, mask, positions, cache) -> torch.Tensor:
    output = model(
        input_ids=ids, attention_mask=mask, position_ids=positions, cache=cache, use_cache=True, logits_to_keep=1
    )
    return output.logits[:, -1].float()


@torch.no_grad()
def sample(
    model,
    jobs: list[Job],
    marks: ResponseFormat,
    pad_id: int,
    batch_size: int = 256,
    prefill_tokens: int = 16384,
    compact_below: float = 0.5,
    batch_tokens: int | None = None,
) -> dict[str, float]:
    """Fills in every job; returns throughput counters. Jobs run in batches of similar prefix length, left-padded, of
    at most `batch_size` rows and, with `batch_tokens`, at most that many cache positions (rows times the longest
    prefix plus its `max_new`); a batch prefills in chunks of at most `prefill_tokens` query tokens and drops its
    finished rows from the cache once fewer than `compact_below` of them still write."""
    device = model.get_input_embeddings().weight.device
    order = sorted(range(len(jobs)), key=lambda index: len(jobs[index].prefix))
    groups = _batches([len(jobs[index].prefix) + jobs[index].max_new for index in order], batch_size, batch_tokens)
    started, written, steps = time.monotonic(), 0, 0
    batches = len(groups)
    for number, group in enumerate(groups, start=1):
        rows = [_Row(jobs[order[at]], marks) for at in group]
        width = max(len(row.job.prefix) for row in rows)
        ids = torch.full((len(rows), width), pad_id, dtype=torch.long)
        mask = torch.zeros((len(rows), width), dtype=torch.long)
        for slot, row in enumerate(rows):
            ids[slot, width - len(row.job.prefix) :] = torch.tensor(row.job.prefix)
            mask[slot, width - len(row.job.prefix) :] = 1
        ids, mask = ids.to(device), mask.to(device)
        positions = (mask.cumsum(-1) - 1).clamp(min=0)
        keys = torch.tensor([row.job.key for row in rows], dtype=torch.int64, device=device)
        cache = DynamicCache(config=model.config)
        chunk = max(1, prefill_tokens // len(rows))
        for start in range(0, width, chunk):
            stop = min(width, start + chunk)
            logits = _forward(model, ids[:, start:stop], mask[:, :stop], positions[:, start:stop], cache)
        _grow_in_place(cache)
        position = positions[:, -1]
        while True:
            at = torch.tensor([row.job.offset + len(row.job.tokens) for row in rows], device=device)
            drawn = draw(logits, keys, at).tolist()
            for slot, row in enumerate(rows):
                if not row.done:
                    forced = row.next_forced()
                    row.take(drawn[slot] if forced is None else forced)
                    written += 1
            steps += 1
            if steps % 1000 == 0:
                logger.info(f"batch {number}/{batches}: {len(rows)} rows, {written} tokens after {steps} steps")
            live = [slot for slot, row in enumerate(rows) if not row.done]
            if not live:
                break
            if len(live) < compact_below * len(rows):
                index = torch.tensor(live, device=device)
                cache.batch_select_indices(index)
                rows = [rows[slot] for slot in live]
                mask, position, keys = mask[index], position[index], keys[index]
            last = torch.tensor([row.job.tokens[-1] for row in rows], device=device)[:, None]
            mask = torch.cat([mask, torch.ones_like(mask[:, :1])], dim=-1)
            position = position + 1
            logits = _forward(model, last, mask, position[:, None], cache)
        elapsed = time.monotonic() - started
        logger.info(
            f"batch {number}/{batches}: {written} tokens, {steps} steps in {elapsed:.0f} s "
            f"({written / elapsed:.0f} tok/s)"
        )
    elapsed = time.monotonic() - started
    return {"tokens": written, "steps": steps, "seconds": elapsed, "tokens_per_second": written / max(elapsed, 1e-9)}
