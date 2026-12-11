"""A widened memory computes what the saved one did, its vector reads included, and holds the new heads' weights."""

import pytest
import torch

from memory.delta import DeltaMemory
from memory.widen import widen_memory

pytestmark = pytest.mark.cpu


def _memory(heads: int) -> DeltaMemory:
    return DeltaMemory(
        32, heads, 8, 8, key_shift=True, tie_query_key=True, gated=True, read_vectors=True, vector_layers=(3,)
    )


def test_a_widened_memory_computes_what_it_did():
    torch.manual_seed(0)
    old = _memory(2)
    # Trained outputs: the zero init of out, the vector reads' out and found would make any widening look exact.
    for weight in (old.out.weight, old.vector_read.out.weight, old.layer_reads["3"].out.weight, old.found.weight):
        torch.nn.init.normal_(weight)
    config = {"memory_mode": "memory", "memory_heads": 2, "value_dim": 8}
    widened = widen_memory({"memory": old.state_dict(), "config": config}, 4)
    new = _memory(4)
    new.load_state_dict(widened["memory"])
    hidden, vectors = torch.randn(2, 6, 32), torch.randn(2, 3, 32)
    with torch.no_grad():
        out_old, state_old, _ = old(hidden)
        out_new, state_new, _ = new(hidden)
        torch.testing.assert_close(out_new, out_old)
        torch.testing.assert_close(state_new[:, :2], state_old)
        reads_old, reads_new = old.read_heads(hidden, state_old), new.read_heads(hidden, state_new)
        torch.testing.assert_close(
            new.add_read(hidden, reads_new, new.gate_of(hidden, reads_new), vectors),
            old.add_read(hidden, reads_old, old.gate_of(hidden, reads_old), vectors),
        )
        torch.testing.assert_close(new.layer_reads["3"](hidden, vectors), old.layer_reads["3"](hidden, vectors))
    assert widened["config"]["memory_heads"] == 4
    assert state_new[:, 2:].abs().sum() > 0  # the new heads write


def test_widening_to_no_more_heads_is_refused():
    config = {"memory_mode": "memory", "memory_heads": 2, "value_dim": 8}
    with pytest.raises(ValueError, match="widen it to more"):
        widen_memory({"memory": _memory(2).state_dict(), "config": config}, 2)
