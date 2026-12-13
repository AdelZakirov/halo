"""The loop's spec and the bridge that joins two passes of the looped block, with the adapters that give each later
pass its own update of the block's attention projections, in plain torch: the HF model in looped.model and the vLLM
model in looped.vllm_loop both build on them."""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import nn

SPEC_FILE = "loop.json"
BRIDGE_FILE = "loop_bridge.safetensors"
ADAPTED_PROJECTIONS = ("q", "k", "v", "o")


@dataclass
class LoopSpec:
    """Which layers loop, how many passes a forward runs, the bridge's size, and the rank of the attention adapters it
    holds for each of its first `adapter_passes` later passes (none at rank 0)."""

    start: int = 8
    end: int = 16
    passes: int = 1
    rank: int = 1536
    max_passes: int = 8
    adapter_rank: int = 0
    adapter_passes: int = 0

    @property
    def block_length(self) -> int:
        return self.end - self.start

    def validate(self, config) -> None:
        """Raises on a block outside the model, a pass count the bridge has no embedding for, or a block whose last
        and first layer share an attention type on an interleaved model, which would put two layers of one type next to
        each other at every pass seam."""
        if not 0 <= self.start < self.end <= config.num_hidden_layers:
            raise ValueError(
                f"loop block [{self.start}, {self.end}) is not a non-empty range of the model's "
                f"{config.num_hidden_layers} layers"
            )
        if not 1 <= self.passes <= self.max_passes:
            raise ValueError(f"loop passes={self.passes} must lie in [1, max_passes={self.max_passes}]")
        if self.adapter_rank and not self.passes - 1 <= self.adapter_passes < self.max_passes:
            raise ValueError(
                f"loop passes={self.passes} needs adapters for {self.passes - 1} later passes; the bridge holds "
                f"adapter_passes={self.adapter_passes} (at most max_passes - 1 = {self.max_passes - 1})"
            )
        types = config.layer_types
        if len(set(types)) > 1 and types[self.end - 1] == types[self.start]:
            raise ValueError(
                f"layers {self.end - 1} and {self.start} are both {types[self.start]}: the block's pass seam would "
                "break the model's interleaving of attention types; give the block an even length"
            )


class PassAdapter(nn.Module):
    """A rank-r update of one projection on one later pass, up(down(x)) at LoRA's scale alpha/r = 2, in fp32; `up`
    starts at zero, so a new adapter leaves its pass as it was."""

    def __init__(self, in_features: int, out_features: int, rank: int):
        super().__init__()
        self.down = nn.Linear(in_features, rank, bias=False, dtype=torch.float32)
        self.up = nn.Linear(rank, out_features, bias=False, dtype=torch.float32)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (2.0 * self.up(self.down(x.float()))).to(x.dtype)


class LoopBridge(nn.Module):
    """What joins two passes of the block. A later pass reads the previous pass's output plus a learned pass embedding
    and a rank-`rank` mix of the RMS-normalized block input and previous output; its output enters through tanh(gate),
    which starts at zero. `adapters[p][i][name]` updates projection `name` of the block's i-th layer on later pass
    p + 1. Its weights and arithmetic stay fp32 over the bf16 residual stream."""

    def __init__(self, spec: LoopSpec, config):
        super().__init__()
        hidden_size = config.hidden_size
        self.hidden_size, self.eps = hidden_size, config.rms_norm_eps
        self.down = nn.Linear(2 * hidden_size, spec.rank, bias=False, dtype=torch.float32)
        self.up = nn.Linear(spec.rank, hidden_size, bias=False, dtype=torch.float32)
        self.pass_embedding = nn.Parameter(torch.zeros(spec.max_passes - 1, hidden_size, dtype=torch.float32))
        self.gate = nn.Parameter(torch.zeros(hidden_size, dtype=torch.float32))
        self.reset_parameters()
        head_dim = getattr(config, "head_dim", None) or hidden_size // config.num_attention_heads
        heads = config.num_attention_heads * head_dim
        key_values = config.num_key_value_heads * head_dim
        shapes = dict(
            zip(
                ADAPTED_PROJECTIONS,
                [(hidden_size, heads), (hidden_size, key_values), (hidden_size, key_values), (heads, hidden_size)],
                strict=True,
            )
        )
        self.adapters = nn.ModuleList(
            nn.ModuleList(
                nn.ModuleDict({name: PassAdapter(*shape, spec.adapter_rank) for name, shape in shapes.items()})
                for _ in range(spec.block_length)
            )
            for _ in range(spec.adapter_passes if spec.adapter_rank else 0)
        )

    def reset_parameters(self) -> None:
        nn.init.normal_(self.down.weight, std=(2 * self.hidden_size) ** -0.5)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.pass_embedding)
        nn.init.zeros_(self.gate)

    def pass_input(self, pass_index: int, block_input: torch.Tensor, previous: torch.Tensor) -> torch.Tensor:
        shape = (self.hidden_size,)
        mixed = torch.cat(
            [F.rms_norm(block_input.float(), shape, eps=self.eps), F.rms_norm(previous.float(), shape, eps=self.eps)],
            dim=-1,
        )
        start = previous.float() + self.pass_embedding[pass_index - 1] + self.up(self.down(mixed))
        return start.to(previous.dtype)

    def merge(self, previous: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        kept = previous.float()
        return (kept + torch.tanh(self.gate) * (output.float() - kept)).to(previous.dtype)


def read_loop(directory: str | Path, passes: int | None = None, device: str = "cpu") -> tuple[LoopSpec, dict]:
    """The spec saved in directory, at `passes` when given, and its bridge's fp32 weights on device."""
    directory = Path(directory)
    spec = LoopSpec(**json.loads((directory / SPEC_FILE).read_text()))
    if passes is not None:
        spec.passes = passes
    return spec, load_file(directory / BRIDGE_FILE, device=device)
