# ruff: noqa: T201  (the accuracy per query kind while training)
"""A toy test of the delta-rule memory. A model reads a session of facts (name value, or name DEL), then a second
session that cannot attend to the first asks for names and must answer each one's latest value, UNKNOWN for a deleted
or never-mentioned name. The first session writes the memory in one forward pass, the second only reads it. Mode
`memory` carries the memory state from the first session to the second, `none` gives the second an empty memory,
`context` has no memory and reads both sessions as one sequence. Mode `memory` also checks the writes
(--write-loss, --write-check). Every example draws its names and values afresh, so no weight trained by gradient steps holds them.
--memory-kind network puts memory.network's per-head network in place of the delta rule's matrix:
    uv run --no-project --with torch --with numpy python -m memory.toy memory --facts 16 --out data/memory_toy/m16.json
"""

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from memory.delta import DeltaMemory
from memory.network import NetworkMemory

NAMES, VALUES = 1000, 1000
MEMO, ASK, DEL, UNKNOWN = range(4)
FIRST_NAME = 4
FIRST_VALUE = FIRST_NAME + NAMES
VOCAB = FIRST_VALUE + VALUES
KINDS = ("once", "overwritten", "deleted", "absent")
EVAL_SEED = 12345


@dataclass
class Batch:
    facts: torch.Tensor  # [batch, 1 + 2 (facts + edits)]: MEMO, then name value or name DEL pairs
    queries: torch.Tensor  # [batch, 1 + asked]: ASK, then names
    answers: torch.Tensor  # [batch, asked]: the latest value token, or UNKNOWN
    kinds: torch.Tensor  # [batch, asked]: index into KINDS
    first_values: torch.Tensor  # [batch, asked]: the name's first value token, -1 where it has none


def edits_for(facts: int) -> int:
    return facts // 4


def queries_for(facts: int) -> tuple[int, int]:
    """Names asked that the session set, and names asked that it never mentioned."""
    return max(1, facts // 2), max(2, facts // 8)


def build_batch(size: int, facts: int, generator: torch.Generator) -> Batch:
    """Each row sets `facts` distinct names, then edits random ones of them: half the edits set a new value, half
    delete."""
    device = generator.device
    edits, (asked, absent) = edits_for(facts), queries_for(facts)
    rows = torch.arange(size, device=device)
    order = torch.rand(size, NAMES, generator=generator, device=device).argsort(1)
    pool, missing = order[:, :facts], order[:, facts : facts + absent]
    first = torch.randint(VALUES, (size, facts), generator=generator, device=device)
    value, deleted = first.clone(), torch.zeros(size, facts, dtype=torch.bool, device=device)
    writes = torch.ones(size, facts, dtype=torch.long, device=device)
    slot = torch.randint(facts, (size, edits), generator=generator, device=device)
    erase = torch.rand(size, edits, generator=generator, device=device) < 0.5
    new = torch.randint(VALUES, (size, edits), generator=generator, device=device)
    for e in range(edits):
        at = slot[:, e]
        value[rows, at] = torch.where(erase[:, e], value[rows, at], new[:, e])
        deleted[rows, at] = erase[:, e]
        writes[rows, at] += 1
    sets = torch.stack([pool + FIRST_NAME, first + FIRST_VALUE], -1).flatten(1)
    changes = torch.stack([pool.gather(1, slot) + FIRST_NAME, torch.where(erase, DEL, new + FIRST_VALUE)], -1)
    facts_tokens = torch.cat([torch.full((size, 1), MEMO, device=device), sets, changes.flatten(1)], 1)

    pick = torch.rand(size, facts, generator=generator, device=device).argsort(1)[:, :asked]
    gone = deleted.gather(1, pick)
    names = torch.cat([pool.gather(1, pick), missing], 1)
    answers = torch.cat(
        [torch.where(gone, UNKNOWN, value.gather(1, pick) + FIRST_VALUE), torch.full_like(missing, UNKNOWN)], 1
    )
    kinds = torch.cat([torch.where(gone, 2, (writes.gather(1, pick) > 1).long()), torch.full_like(missing, 3)], 1)
    first_values = torch.cat([first.gather(1, pick) + FIRST_VALUE, torch.full_like(missing, -1)], 1)
    shuffle = torch.rand(size, asked + absent, generator=generator, device=device).argsort(1)
    names, answers, kinds, first_values = (t.gather(1, shuffle) for t in (names, answers, kinds, first_values))
    queries = torch.cat([torch.full((size, 1), ASK, device=device), names + FIRST_NAME], 1)
    return Batch(facts_tokens, queries, answers, kinds, first_values)


def facts_at(step: int, facts: int, curriculum: int) -> int:
    """Facts per example at a training step: from 1 at step 1 up to `facts` at step `curriculum`, then `facts`."""
    if curriculum <= 0:
        return facts
    return max(1, min(facts, round(facts * step / curriculum)))


class ToyModel(nn.Module):
    """A small causal transformer with an optional memory layer after `memory_after` of its blocks. Each position also
    reads the previous token's embedding (a token shift), so a value position holds its name without an attention
    head having to learn that first."""

    def __init__(
        self,
        width: int,
        layers: int,
        heads: int,
        max_tokens: int,
        memory: DeltaMemory | NetworkMemory | None,
        memory_after: int,
    ):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, width)
        self.previous = nn.Linear(width, width, bias=False)
        self.position = nn.Embedding(max_tokens, width)
        self.blocks = nn.ModuleList(
            nn.TransformerEncoderLayer(width, heads, 4 * width, dropout=0.0, batch_first=True, norm_first=True)
            for _ in range(layers)
        )
        self.memory, self.memory_after = memory, memory_after
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, VOCAB)
        self.head.weight = self.embed.weight  # copying a token from the session is then a match of embeddings
        for table in (self.embed, self.position):
            nn.init.normal_(table.weight, std=0.02)

    def forward(
        self, tokens: torch.Tensor, state: torch.Tensor | None = None, write: bool = True, recall: str | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """The logits, the memory state, and with recall the logits of what the memory holds under each previous
        token's query, which for a fact's second token is the fact's name: right after the token's write with recall
        `immediate`, in the state after the whole pass with `final`."""
        length = tokens.shape[1]
        embedded = self.embed(tokens)
        x = embedded + self.previous(F.pad(embedded, (0, 0, 1, 0))[:, :-1])
        x = x + self.position(torch.arange(length, device=tokens.device))
        mask = nn.Transformer.generate_square_subsequent_mask(length, device=tokens.device)
        for index, block in enumerate(self.blocks):
            if index == self.memory_after and self.memory is not None:
                previous = F.pad(x, (0, 0, 1, 0))[:, :-1]
                x, state, recalled = self.memory(x, state, write, previous if recall == "immediate" else None)
                if recall == "final":
                    recalled = self.memory.read(previous, state)
            x = block(x, src_mask=mask, is_causal=True)
        recall_logits = self.head(self.norm(recalled)) if recall else None
        return self.head(self.norm(x)), state, recall_logits


def answer_logits(
    model: ToyModel, mode: str, batch: Batch, recall: str | None = None
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """[batch, asked, VOCAB]: the forecast at each asked name; with recall in mode `memory`, also the write check's
    logits at each fact's second token, [batch, facts + edits, VOCAB]."""
    if mode == "context":
        logits, _, _ = model(torch.cat([batch.facts, batch.queries], 1))
        return logits[:, -batch.answers.shape[1] :], None
    state, recall_logits = None, None
    if mode == "memory":
        _, state, recall_logits = model(batch.facts, recall=recall)
    logits, _, _ = model(batch.queries, state, write=False)
    return logits[:, 1:], None if recall_logits is None else recall_logits[:, 2::2]


def written(facts: torch.Tensor) -> torch.Tensor:
    """[batch, facts + edits]: what each fact leaves under its name, its value token or UNKNOWN after DEL."""
    second = facts[:, 2::2]
    return torch.where(second == DEL, UNKNOWN, second)


def latest(facts: torch.Tensor) -> torch.Tensor:
    """[batch, facts + edits]: what the session leaves under each fact's name at its end, the value or UNKNOWN that
    the name's last fact wrote."""
    names, values = facts[:, 1::2], written(facts)
    order = torch.arange(names.shape[1], device=facts.device)
    last = torch.where(names[:, :, None] == names[:, None, :], order, -1).amax(-1)
    return values.gather(1, last)


@torch.no_grad()
def evaluate(model: ToyModel, mode: str, facts: int, batches: int, size: int, device: torch.device) -> dict:
    """Accuracy per query kind on the same examples every call, and how often an overwritten name gets its first value."""
    generator = torch.Generator(device).manual_seed(EVAL_SEED)
    hits, counts, stale = torch.zeros(len(KINDS)), torch.zeros(len(KINDS)), 0
    model.eval()
    for _ in range(batches):
        batch = build_batch(size, facts, generator)
        guess = answer_logits(model, mode, batch)[0].argmax(-1)
        for kind in range(len(KINDS)):
            mine = batch.kinds == kind
            hits[kind] += (guess[mine] == batch.answers[mine]).sum().item()
            counts[kind] += mine.sum().item()
        overwritten = batch.kinds == 1
        stale += (guess[overwritten] == batch.first_values[overwritten]).sum().item()
    model.train()
    result = {kind: round((hits[i] / counts[i]).item(), 4) for i, kind in enumerate(KINDS)}
    result["all"] = round((hits.sum() / counts.sum()).item(), 4)
    result["overwritten_first_value"] = round(stale / counts[1].item(), 4)
    return result


def train(args: argparse.Namespace) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    asked, absent = queries_for(args.facts)
    session = 1 + 2 * (args.facts + edits_for(args.facts))
    memory = None
    if args.mode != "context" and args.memory_kind == "matrix":
        memory = DeltaMemory(args.width, args.memory_heads, args.key_dim, args.value_dim)
    elif args.mode != "context":
        memory = NetworkMemory(
            args.width, args.memory_heads, args.key_dim, args.value_dim, args.hidden_dim, args.chunk
        )
    model = ToyModel(args.width, args.layers, args.heads, session + 1 + asked + absent, memory, args.memory_after)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    warmup = min(200, args.steps // 10)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: min(1.0, (step + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, step / args.steps))),
    )
    generator = torch.Generator(device).manual_seed(args.seed)
    history, started = [], time.time()
    for step in range(1, args.steps + 1):
        batch = build_batch(args.batch, facts_at(step, args.facts, args.curriculum), generator)
        recall = args.write_check if args.write_loss > 0 else None
        answers, recall_logits = answer_logits(model, args.mode, batch, recall=recall)
        loss = F.cross_entropy(answers.flatten(0, 1), batch.answers.flatten())
        check = torch.zeros((), device=device)
        if recall_logits is not None:
            targets = written(batch.facts) if args.write_check == "immediate" else latest(batch.facts)
            check = F.cross_entropy(recall_logits.flatten(0, 1), targets.flatten())
        optimizer.zero_grad(set_to_none=True)
        (loss + args.write_loss * check).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        if step % args.eval_every == 0 or step == args.steps:
            accuracy = evaluate(model, args.mode, args.facts, 8, args.batch, device)
            history.append(
                {"step": step, "loss": round(loss.item(), 4), "write_loss": round(check.item(), 4), **accuracy}
            )
            print(
                f"step {step} loss {loss.item():.3f} write {check.item():.3f} {accuracy} {time.time() - started:.0f}s",
                flush=True,
            )
    return {
        "config": vars(args) | {"out": str(args.out), "tokens_per_session": [session, 1 + asked + absent]},
        "parameters": sum(p.numel() for p in model.parameters()),
        "seconds": round(time.time() - started),
        "history": history,
        "final": evaluate(model, args.mode, args.facts, 50, args.batch, device),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["memory", "none", "context"])
    parser.add_argument("--facts", type=int, default=16, help="distinct names the first session sets")
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4, help="attention heads")
    parser.add_argument("--memory-after", type=int, default=2, help="blocks before the memory layer")
    parser.add_argument("--memory-heads", type=int, default=4)
    parser.add_argument("--key-dim", type=int, default=64)
    parser.add_argument("--value-dim", type=int, default=64)
    parser.add_argument(
        "--memory-kind",
        choices=["matrix", "network"],
        default="matrix",
        help="matrix: the delta rule's key_dim x value_dim matrix per head; network: memory.network's two-layer "
        "network per head, (key_dim + value_dim) x hidden_dim numbers",
    )
    parser.add_argument("--hidden-dim", type=int, default=128, help="the network memory's hidden size")
    parser.add_argument("--chunk", type=int, default=1, help="tokens per write step of the network memory")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument(
        "--curriculum",
        type=int,
        default=0,
        help="steps over which the facts per example grow from 1 to --facts; 0 trains on --facts from the start",
    )
    parser.add_argument(
        "--write-loss",
        type=float,
        default=1.0,
        help="weight of the write check in mode memory: a read under each fact's name must give its value, or "
        "UNKNOWN after DEL; 0 trains on the answers alone",
    )
    parser.add_argument(
        "--write-check",
        choices=["immediate", "final"],
        default="immediate",
        help="immediate reads right after the fact's write and wants that fact's value; final reads the state after "
        "the whole session and wants the name's latest value, so a memory that keeps only its last write fails it",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True, help="the JSON file to write")
    args = parser.parse_args()
    result = train(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    print(f"final {result['final']} to {args.out}")


if __name__ == "__main__":
    main()
