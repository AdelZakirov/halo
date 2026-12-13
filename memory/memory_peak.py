#!/usr/bin/env python
"""Where a training step's GPU memory goes: trains one step on each episode of --peak_episodes in file order, as
memory.train would train it, and logs per step the memory held before it, its peak, and the allocations live at that
peak grouped by the line of Halo's, the memory's or transformers' code that made them. A step that fails (out of memory)
is reported the same way, then ends the run. On one GPU:
    python -m memory.memory_peak memory/recipes/<recipe>.yaml --output_dir=$RUN_DIR/peak \
        --peak_episodes=data/datasets/memory_long/peak-probe.jsonl
"""

import json
import logging
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import torch
from datasets import Dataset
from torch.utils.data import SequentialSampler
from transformers import TrainerCallback
from trl import SFTConfig

from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from halo.configs.sft import SFTScriptArguments
from halo.entrypoints.script import parse_script_args, with_distributed_teardown
from memory.chat import Batch
from memory.mini import MemoryArguments
from memory.train import build_trainer

logger = logging.getLogger(__name__)

GIB = 2**30
# The code whose lines name an allocation: the innermost frame in one of these, else the innermost frame.
OWNERS = ("/memory/", "/halo/", "/transformers/", "/peft/")
SHOWN = 25


@dataclass
class PeakArguments:
    peak_episodes: str = field(
        default="", metadata={"help": "a JSONL of episodes, one training step each, in the file's order"}
    )


def _owner(frames: list[dict]) -> str:
    """The allocation's line: `file:line function` of its innermost frame in OWNERS, with the op's frame after it."""
    if not frames:
        return "(no stack)"
    own = next((frame for frame in frames if any(part in frame["filename"] for part in OWNERS)), frames[0])
    path = own["filename"]
    for part in OWNERS:
        if part in path:
            path = part.strip("/") + "/" + path.split(part, 1)[1]
            break
    op = frames[0]["name"]
    return f"{path}:{own['line']} {own['name']}" + ("" if frames[0] is own else f" <- {op}")


def peak_of(trace: list[dict]) -> tuple[int, Counter]:
    """The highest net bytes the trace's allocations reach above what was held when it began, and the bytes live at
    that moment by owning line; a free of a block held before the trace lowers the net count."""
    net = peak = at = 0
    for index, event in enumerate(trace):
        if event["action"] == "alloc":
            net += event["size"]
            if net > peak:
                peak, at = net, index
        elif event["action"] == "free_completed":
            net -= event["size"]
    live = {}
    for event in trace[: at + 1]:
        if event["action"] == "alloc":
            live[event["addr"]] = event
        elif event["action"] == "free_completed":
            live.pop(event["addr"], None)
    owners = Counter()
    for event in live.values():
        owners[_owner(event.get("frames", []))] += event["size"]
    return peak, owners


class StepMemory(TrainerCallback):
    """Records each step's allocations with their Python stacks and logs where its peak went."""

    def __init__(self, sizes: list[dict]):
        self.sizes, self.step = sizes, 0

    def begin(self) -> None:
        torch.cuda.synchronize()
        self.held = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.memory._record_memory_history(enabled="all", context="alloc", stacks="python")

    def report(self, failed: str = "") -> None:
        trace = torch.cuda.memory._snapshot()["device_traces"][torch.cuda.current_device()]
        torch.cuda.memory._record_memory_history(enabled=None)
        peak, owners = peak_of(trace)
        lines = [
            f"step {self.step} {self.sizes[self.step]}{' ' + failed if failed else ''}: held {self.held / GIB:.1f} "
            f"GiB, peak {torch.cuda.max_memory_allocated() / GIB:.1f} GiB allocated "
            f"({torch.cuda.max_memory_reserved() / GIB:.1f} reserved), the step's own peak {peak / GIB:.1f} GiB:"
        ]
        lines += [f"  {size / GIB:7.2f} GiB  {owner}" for owner, size in owners.most_common(SHOWN)]
        logger.info("\n".join(lines))

    def on_step_begin(self, args, state, control, **kwargs):
        self.begin()

    def on_step_end(self, args, state, control, **kwargs):
        self.report()
        self.step += 1


def main():
    args, memory_args, sft_config, model_config, dist_args, peak_args = parse_script_args(
        SFTScriptArguments, MemoryArguments, SFTConfig, ModelArguments, ParallelismArguments, PeakArguments
    )
    episodes = [json.loads(line) for line in Path(peak_args.peak_episodes).read_text().splitlines()]
    sft_config.max_steps = len(episodes)
    trainer, _, _ = build_trainer(args, memory_args, sft_config, model_config, dist_args)
    trainer.train_dataset = Dataset.from_list(episodes)
    # One step per episode in the file's order, so that the longest come last and an out-of-memory step ends the run
    # after the shorter ones have been measured.
    trainer._get_train_sampler = lambda train_dataset=None: SequentialSampler(trainer.train_dataset)
    sizes = []
    for episode in episodes:
        batch = Batch(**trainer.data_collator([episode]))
        sizes.append(
            {
                "words": len(episode["session"].split()),
                "pieces": len(batch.chunks),
                "write_tokens": sum(chunk.notes.numel() for chunk in batch.chunks),
                "questions": len(episode["questions"]),
            }
        )
    logger.info(f"held after loading {torch.cuda.memory_allocated() / GIB:.1f} GiB")
    memory = StepMemory(sizes)
    trainer.add_callback(memory)
    try:
        trainer.train()
    except Exception as error:
        memory.report(f"failed with {type(error).__name__}")
        raise


if __name__ == "__main__":
    with_distributed_teardown(main)()
