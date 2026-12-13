#!/usr/bin/env python
"""One memory run trained by several processes, one per GPU (replicas). Each is a memory.train process that sees one
GPU and a world of one, so the Inkling kernels Halo compiles only in a single process stay on; the replicas average
their gradients over an NCCL group of their own and TaskBlockSampler gives each its rows. Started inside a job with
    python -m memory.replicas --logs $RUN_DIR memory/recipes/<recipe>.yaml --output_dir=$RUN_DIR/output
"""

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from torch.utils.data import Sampler

from memory.self_study import STUDY_KIND

# How long a replica waits for the others: the first step compiles kernels and the model loads differ by minutes.
WAIT = timedelta(minutes=30)


def task_of(questions: list[dict], session: str = "", chunk_words: int = 0) -> str:
    """The task an episode trains, from its questions: STUDY_KIND for a self-study text (memory.self_study), else
    facts (memory.people); with chunk_words, "/pieces" after it for a first session of more words, which is written in
    several pieces and so steps several times slower: a block of such episodes keeps the replicas from waiting on one."""
    task = STUDY_KIND if any(question["kind"] == STUDY_KIND for question in questions) else "facts"
    return f"{task}/pieces" if chunk_words and len(session.split()) > chunk_words else task


class TaskBlockSampler(Sampler[int]):
    """The row indices one of `replicas` processes trains on, `batch_size` rows per micro-batch: each task's rows in a
    seeded random order, cut into blocks of batch_size × replicas, the blocks of every task in one seeded random order,
    and this replica's share of each block. So at every micro-batch all replicas train rows of one task, on rows no
    other replica draws; a task's last rows that fill no block wait for the next epoch's order."""

    def __init__(self, tasks: list[str], batch_size: int, replicas: int, rank: int, seed: int):
        if not 0 <= rank < replicas:
            raise ValueError(f"replica rank {rank} is not one of {replicas} replicas")
        self.batch_size, self.replicas, self.rank, self.seed = batch_size, replicas, rank, seed
        self.rows = {task: [i for i, own in enumerate(tasks) if own == task] for task in sorted(set(tasks))}
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        block = self.batch_size * self.replicas
        return sum(len(rows) // block for rows in self.rows.values()) * self.batch_size

    def __iter__(self) -> Iterator[int]:
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        size = self.batch_size * self.replicas
        blocks = []
        for rows in self.rows.values():
            shuffled = [rows[i] for i in torch.randperm(len(rows), generator=generator).tolist()]
            blocks += [shuffled[start : start + size] for start in range(0, len(shuffled) - size + 1, size)]
        share = slice(self.rank * self.batch_size, (self.rank + 1) * self.batch_size)
        for i in torch.randperm(len(blocks), generator=generator).tolist():
            yield from blocks[i][share]


def _in_place_flat(tensors: list[torch.Tensor], collective: Callable[[torch.Tensor], None]) -> None:
    """Runs `collective` on one flat copy of the tensors per dtype and copies the result back into them."""
    by_dtype = {}
    for tensor in tensors:
        by_dtype.setdefault(tensor.dtype, []).append(tensor)
    for group in by_dtype.values():
        flat = torch.cat([tensor.reshape(-1) for tensor in group])
        collective(flat)
        for tensor, part in zip(group, flat.split([tensor.numel() for tensor in group]), strict=True):
            tensor.copy_(part.view_as(tensor))


class ReplicaGroup:
    """Replica `rank` of `size` processes on one host, joined by a TCP store on 127.0.0.1 at `port` and an NCCL group
    over it. Every replica calls each method the same number of times in the same order."""

    def __init__(self, rank: int, size: int, port: int):
        if not 0 <= rank < size or port <= 0:
            raise ValueError(f"replica {rank} of {size} at port {port}: start replicas with python -m memory.replicas")
        self.rank, self.size = rank, size
        self.store = dist.TCPStore("127.0.0.1", port, size, rank == 0, timeout=WAIT, wait_for_workers=True)
        self.nccl = dist.ProcessGroupNCCL(self.store, rank, size, WAIT)
        self._gathers = 0

    def _sum(self, flat: torch.Tensor) -> None:
        options = dist.AllreduceOptions()
        options.reduceOp = dist.ReduceOp.SUM
        self.nccl.allreduce([flat], options).wait()

    def broadcast(self, params: list[torch.Tensor]) -> None:
        """COLLECTIVE. Replica 0's values of `params` on every replica."""
        options = dist.BroadcastOptions()
        options.rootRank = 0

        def from_first(flat: torch.Tensor) -> None:
            self.nccl.broadcast([flat], options).wait()

        with torch.no_grad():
            _in_place_flat(params, from_first)

    def average_gradients(self, params: list[torch.Tensor]) -> None:
        """COLLECTIVE. Each parameter's gradient replaced by its mean over the replicas; a parameter with no gradient
        on a replica counts there as a zero gradient, so that every replica reduces the same tensors."""
        grads = []
        for param in params:
            if param.grad is None:
                param.grad = torch.zeros_like(param)
            grads.append(param.grad)

        def mean(flat: torch.Tensor) -> None:
            self._sum(flat)
            flat.div_(self.size)

        _in_place_flat(grads, mean)

    def gather(self, value):
        """COLLECTIVE. Every replica's `value`, a JSON value, in rank order, through the store."""
        key = f"gather/{self._gathers}"
        self._gathers += 1
        self.store.set(f"{key}/{self.rank}", json.dumps(value))
        return [json.loads(self.store.get(f"{key}/{rank}")) for rank in range(self.size)]

    def verify_identical(self, params: list[torch.Tensor]) -> None:
        """COLLECTIVE. Raises unless every replica holds the same `params`: the same averaged gradients and the same
        optimizer step keep them bitwise equal, so a difference means a replica skipped a reduction."""
        with torch.no_grad():
            fingerprint = [sum(param.double().sum().item() for param in params),
                           sum(param.double().abs().sum().item() for param in params)]  # fmt: skip
        fingerprints = self.gather(fingerprint)
        if any(other != fingerprints[0] for other in fingerprints):
            raise RuntimeError(
                f"the replicas' trained parameters differ (sum, absolute sum per replica: {fingerprints}): a replica "
                "stepped without the averaged gradients, so the run's result is no single model's. Rerun the job."
            )


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--logs", type=Path, required=True, help="directory for the output of replicas 1 and up")
    parser.add_argument("train", nargs=argparse.REMAINDER, help="memory.train's arguments: the recipe, then overrides")
    args = parser.parse_args()
    devices = [device for device in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if device]
    if len(devices) < 2:
        raise SystemExit(f"memory.replicas starts one process per GPU of CUDA_VISIBLE_DEVICES, here {devices}: "
                         "run python -m memory.train on one GPU")  # fmt: skip
    port = _free_port()
    processes = []
    for rank, device in enumerate(devices):
        command = [sys.executable, "-m", "memory.train", *args.train,
                   f"--replicas={len(devices)}", f"--replica_rank={rank}", f"--replica_port={port}"]  # fmt: skip
        env = os.environ | {"CUDA_VISIBLE_DEVICES": device}
        if rank == 0:
            processes.append(subprocess.Popen(command, env=env))
        else:
            with (args.logs / f"replica-{rank}.log").open("w") as log:
                processes.append(subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT))
    # A replica that dies leaves the others waiting in a collective, so the first failure stops them all.
    while True:
        codes = [process.poll() for process in processes]
        failed = next((code for code in codes if code not in (None, 0)), None)
        if failed is not None:
            for process in processes:
                if process.poll() is None:
                    process.terminate()
            raise SystemExit(f"replica {codes.index(failed)} exited with {failed}; stopped the others")
        if all(code == 0 for code in codes):
            return
        time.sleep(5)


if __name__ == "__main__":
    main()
