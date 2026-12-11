"""Widens a saved delta memory (memory.pt) to more heads without changing what it computes: each new head's query,
key, value, write strength and vector-read projections start as a fresh nn.Linear's, and every output column and
gate weight that reads a new head starts at zero, so the model runs as before and the new heads learn from there:
    python -m memory.widen runs/mem-key-long3/output/memory.pt --heads 16 --out runs/mem-wide/init/memory.pt
"""

import argparse
import math
from pathlib import Path

import torch


def _fresh_rows(rows: int, fan_in: int, like: torch.Tensor) -> torch.Tensor:
    """rows of an nn.Linear weight (or bias) of fan_in inputs at its default init: uniform within 1 / sqrt(fan_in)."""
    bound = 1 / math.sqrt(fan_in)
    return torch.empty(rows, *like.shape[1:], dtype=like.dtype, device=like.device).uniform_(-bound, bound)


def _zero_columns(weight: torch.Tensor, columns: int) -> torch.Tensor:
    return torch.cat([weight, weight.new_zeros(weight.shape[0], columns)], dim=1)


def _widen_vector_read(state: dict, prefix: str, heads: int, new_heads: int, head_dim: int) -> None:
    """A VectorRead's query and key/value rows of the new heads, fresh, and its output columns of them, zero."""
    query = state[f"{prefix}query.weight"]
    fan_in = query.shape[1]
    state[f"{prefix}query.weight"] = torch.cat([query, _fresh_rows((new_heads - heads) * head_dim, fan_in, query)])
    key_value = state[f"{prefix}key_value.weight"].view(2, heads * head_dim, fan_in)
    added = torch.stack([_fresh_rows((new_heads - heads) * head_dim, fan_in, key_value[0]) for _ in range(2)])
    state[f"{prefix}key_value.weight"] = torch.cat([key_value, added], dim=1).reshape(-1, fan_in)
    state[f"{prefix}out.weight"] = _zero_columns(state[f"{prefix}out.weight"], (new_heads - heads) * head_dim)


def widen_memory(saved: dict, new_heads: int) -> dict:
    """saved (memory.pt's {"memory", "config"}) with its delta memory widened to new_heads heads, the config's
    memory_heads with it; the slot memory and the gate's hidden-state weights are kept as they are."""
    config = dict(saved["config"])
    heads, value_dim = config["memory_heads"], config["value_dim"]
    if new_heads <= heads:
        raise ValueError(f"the memory has {heads} heads already: widen it to more, not {new_heads}")
    prefix = "matrix." if config["memory_mode"] == "hybrid" else ""
    state = dict(saved["memory"])
    project = state[f"{prefix}project.weight"]
    per_head, fan_in = project.shape[0] // heads, project.shape[1]
    state[f"{prefix}project.weight"] = torch.cat(
        [project, _fresh_rows((new_heads - heads) * per_head, fan_in, project)]
    )
    state[f"{prefix}beta.weight"] = torch.cat(
        [state[f"{prefix}beta.weight"], _fresh_rows(new_heads - heads, fan_in, state[f"{prefix}beta.weight"])]
    )
    state[f"{prefix}beta.bias"] = torch.cat(
        [state[f"{prefix}beta.bias"], _fresh_rows(new_heads - heads, fan_in, state[f"{prefix}beta.bias"])]
    )
    state[f"{prefix}out.weight"] = _zero_columns(state[f"{prefix}out.weight"], (new_heads - heads) * value_dim)
    if f"{prefix}found.weight" in state:
        state[f"{prefix}found.weight"] = _zero_columns(state[f"{prefix}found.weight"], new_heads - heads)
    reads = {
        name[: -len("query.weight")] for name in state if name.startswith(prefix) and name.endswith("query.weight")
    }
    for read in reads:
        _widen_vector_read(state, read, heads, new_heads, value_dim)
    config["memory_heads"] = new_heads
    return {"memory": state, "config": config}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("memory", type=Path, help="a run's memory.pt")
    parser.add_argument("--heads", type=int, required=True, help="the widened memory's heads")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    widened = widen_memory(torch.load(args.memory, map_location="cpu"), args.heads)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(widened, args.out)


if __name__ == "__main__":
    main()
