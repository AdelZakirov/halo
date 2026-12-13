"""memory.memory_peak's reading of an allocation trace: the step's peak and what is live at it, by owning line."""

import pytest

from memory.memory_peak import _owner, peak_of

pytestmark = pytest.mark.cpu


def _alloc(addr: int, size: int, line: int) -> dict:
    frames = [
        {"filename": "/usr/lib/torch/functional.py", "line": 1, "name": "op"},
        {"filename": "/workspace/memory/mini.py", "line": line, "name": "losses"},
    ]
    return {"action": "alloc", "addr": addr, "size": size, "frames": frames}


def _free(addr: int, size: int) -> dict:
    return {"action": "free_completed", "addr": addr, "size": size}


def test_the_peak_counts_what_is_live_at_its_moment_by_line():
    trace = [_alloc(1, 10, 100), _alloc(2, 20, 200), _free(1, 10), _alloc(3, 5, 300), _free(2, 20)]
    peak, owners = peak_of(trace)
    assert peak == 30
    assert owners == {"memory/mini.py:100 losses <- op": 10, "memory/mini.py:200 losses <- op": 20}


def test_a_free_of_a_block_held_before_the_trace_lowers_the_peak():
    trace = [_free(9, 50), _alloc(1, 30, 100), _alloc(2, 30, 200)]
    peak, owners = peak_of(trace)
    assert peak == 10
    assert sum(owners.values()) == 60


def test_an_allocation_is_named_by_its_innermost_frame_in_the_toolkits():
    frames = [
        {"filename": "/usr/lib/python3/site-packages/torch/nn/functional.py", "line": 5, "name": "linear"},
        {"filename": "/usr/lib/python3/site-packages/transformers/models/x/modeling_x.py", "line": 7, "name": "fwd"},
    ]
    assert _owner(frames) == "transformers/models/x/modeling_x.py:7 fwd <- linear"
