"""The delta-rule memory: a write under a key reads back its value in a later call, a second write under the key
replaces the first, a zero value erases it, and a read in a later call carries gradient into the writes. A context
window lets queries and keys see only the tokens just before theirs."""

import pytest
import torch

from memory.delta import DeltaMemory, LocalAttention, delta_rule

KEY_DIM, VALUE_DIM = 8, 5


def _write(keys: torch.Tensor, values: torch.Tensor, beta: float = 1.0) -> torch.Tensor:
    """The state after writing values [n, VALUE_DIM] under keys [n, KEY_DIM] in order, one batch row and one head."""
    k, v = keys[None, :, None], values[None, :, None]
    _, _, state = delta_rule(k, k, v, torch.full(k.shape[:3], beta, dtype=k.dtype))
    return state


def _read(state: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
    """What a later call reads under each key while writing nothing (beta 0): [n, VALUE_DIM]."""
    q = keys[None, :, None]
    reads, _, after = delta_rule(
        q, q, torch.zeros(1, len(keys), 1, VALUE_DIM, dtype=q.dtype), torch.zeros(q.shape[:3], dtype=q.dtype), state
    )
    torch.testing.assert_close(after, state)
    return reads[0, :, 0]


def test_writes_under_orthogonal_keys_read_back_their_values():
    keys = torch.eye(KEY_DIM, dtype=torch.float64)[:4]
    values = torch.randn(4, VALUE_DIM, dtype=torch.float64)

    torch.testing.assert_close(_read(_write(keys, values), keys), values)


def test_a_second_write_under_a_key_replaces_the_first():
    key = torch.eye(KEY_DIM, dtype=torch.float64)[:1]
    first, second = torch.randn(2, 1, VALUE_DIM, dtype=torch.float64)

    torch.testing.assert_close(_read(_write(torch.cat([key, key]), torch.cat([first, second])), key), second)


def test_a_zero_value_erases_its_key_and_leaves_the_others():
    keys = torch.eye(KEY_DIM, dtype=torch.float64)[:2]
    values = torch.randn(2, VALUE_DIM, dtype=torch.float64)
    state = _write(torch.cat([keys, keys[:1]]), torch.cat([values, torch.zeros(1, VALUE_DIM, dtype=torch.float64)]))

    torch.testing.assert_close(
        _read(state, keys), torch.stack([torch.zeros(VALUE_DIM, dtype=torch.float64), values[1]])
    )


def test_beta_sets_the_share_of_the_new_value_written():
    key = torch.eye(KEY_DIM, dtype=torch.float64)[:1]
    value = torch.randn(1, VALUE_DIM, dtype=torch.float64)

    torch.testing.assert_close(_read(_write(key, value, beta=0.25), key), 0.25 * value)


def test_a_sequence_split_across_two_calls_matches_one_call():
    torch.manual_seed(0)
    q, k = (torch.nn.functional.normalize(torch.randn(2, 9, 3, KEY_DIM, dtype=torch.float64), dim=-1) for _ in "qk")
    v, beta = torch.randn(2, 9, 3, VALUE_DIM, dtype=torch.float64), torch.rand(2, 9, 3, dtype=torch.float64)
    whole, _, whole_state = delta_rule(q, k, v, beta)

    head, _, state = delta_rule(q[:, :4], k[:, :4], v[:, :4], beta[:, :4])
    tail, _, split_state = delta_rule(q[:, 4:], k[:, 4:], v[:, 4:], beta[:, 4:], state)

    torch.testing.assert_close(torch.cat([head, tail], dim=1), whole)
    torch.testing.assert_close(split_state, whole_state)


def test_a_read_in_a_later_call_carries_gradient_into_the_write():
    # One write from zero stores beta v k^T, so the read under q is beta (k . q) v and d(read . g)/dv = beta (k . q) g.
    k = torch.nn.functional.normalize(torch.randn(KEY_DIM, dtype=torch.float64), dim=0)
    q = torch.nn.functional.normalize(torch.randn(KEY_DIM, dtype=torch.float64), dim=0)
    value = torch.randn(1, VALUE_DIM, dtype=torch.float64, requires_grad=True)
    g = torch.randn(VALUE_DIM, dtype=torch.float64)

    (_read(_write(k[None], value, beta=0.5), q[None])[0] @ g).backward()

    torch.testing.assert_close(value.grad[0], 0.5 * (k @ q) * g)


def test_the_module_starts_as_the_identity_and_still_writes():
    torch.manual_seed(0)
    layer = DeltaMemory(hidden_size=16, heads=2, key_dim=KEY_DIM, value_dim=VALUE_DIM)
    hidden = torch.randn(3, 7, 16)

    out, state, recalled = layer(hidden)

    torch.testing.assert_close(out, hidden)
    assert recalled is None
    assert state.shape == (3, 2, VALUE_DIM, KEY_DIM)
    assert state.abs().amax() > 0


def test_a_read_only_pass_reads_what_the_write_pass_stored():
    torch.manual_seed(0)
    layer = DeltaMemory(hidden_size=16, heads=2, key_dim=KEY_DIM, value_dim=VALUE_DIM)
    torch.nn.init.normal_(layer.out.weight)
    _, state, _ = layer(torch.randn(3, 7, 16))
    later = torch.randn(3, 5, 16)

    read_only, after, _ = layer(later, state, write=False)

    projected = layer.project(layer.norm(later)).unflatten(-1, (2, -1))[..., :KEY_DIM]
    q = torch.nn.functional.normalize(torch.nn.functional.silu(projected), dim=-1)
    zero_beta, _, _ = delta_rule(q, q, torch.zeros(3, 5, 2, VALUE_DIM), torch.zeros(3, 5, 2), state)
    torch.testing.assert_close(read_only, later + layer.out(zero_beta.flatten(-2)))
    assert after is state


def test_a_recall_query_reads_the_memory_right_after_its_token_writes():
    torch.manual_seed(0)
    q, k, recall_q = (
        torch.nn.functional.normalize(torch.randn(2, 6, 3, KEY_DIM, dtype=torch.float64), dim=-1) for _ in "qkr"
    )
    v, beta = torch.randn(2, 6, 3, VALUE_DIM, dtype=torch.float64), torch.rand(2, 6, 3, dtype=torch.float64)

    _, recalls, _ = delta_rule(q, k, v, beta, recall_q=recall_q)

    for t in range(6):
        _, _, after_t = delta_rule(q[:, : t + 1], k[:, : t + 1], v[:, : t + 1], beta[:, : t + 1])
        torch.testing.assert_close(recalls[:, t], torch.einsum("bhvk,bhk->bhv", after_t, recall_q[:, t]))


def test_read_is_what_a_read_only_pass_adds():
    torch.manual_seed(0)
    layer = DeltaMemory(hidden_size=16, heads=2, key_dim=KEY_DIM, value_dim=VALUE_DIM)
    torch.nn.init.normal_(layer.out.weight)
    _, state, _ = layer(torch.randn(3, 7, 16))
    later = torch.randn(3, 5, 16)

    torch.testing.assert_close(layer.read(later, state), layer(later, state, write=False)[0] - later)


def test_tokens_outside_the_write_mask_leave_the_state_as_it_was():
    torch.manual_seed(0)
    layer = DeltaMemory(hidden_size=16, heads=2, key_dim=KEY_DIM, value_dim=VALUE_DIM)
    hidden, padding = torch.randn(3, 7, 16), torch.randn(3, 4, 16)
    writes = torch.cat([torch.ones(3, 7, dtype=torch.bool), torch.zeros(3, 4, dtype=torch.bool)], 1)

    _, alone, _ = layer(hidden)
    _, padded, _ = layer(torch.cat([hidden, padding], 1), writes=writes)

    torch.testing.assert_close(padded, alone)


def test_with_key_shift_a_value_is_written_under_the_key_of_the_token_before_it():
    torch.manual_seed(0)
    layer = DeltaMemory(hidden_size=16, heads=2, key_dim=KEY_DIM, value_dim=VALUE_DIM, key_shift=True)
    hidden = torch.randn(3, 7, 16)

    _, state, _ = layer(hidden)

    q, k, v = layer._queries_keys_values(hidden)
    beta = torch.sigmoid(layer.beta(layer.norm(hidden)))
    _, _, expected = delta_rule(q[:, 1:], k[:, :-1], v[:, 1:], beta[:, 1:])
    torch.testing.assert_close(state, expected)


def test_keys_are_what_each_token_writes_under_and_queries_what_it_reads_with():
    torch.manual_seed(0)
    hidden = torch.randn(3, 7, 16)
    for key_shift in (False, True):
        layer = DeltaMemory(hidden_size=16, heads=2, key_dim=KEY_DIM, value_dim=VALUE_DIM, key_shift=key_shift)
        torch.nn.init.normal_(layer.out.weight)
        q, k, v = layer._queries_keys_values(hidden)
        beta = torch.sigmoid(layer.beta(layer.norm(hidden)))

        _, state, _ = layer(hidden)

        _, _, expected = delta_rule(q, layer.keys(hidden), v, beta)
        torch.testing.assert_close(state, expected)
        torch.testing.assert_close(layer.queries(hidden), q)
    torch.testing.assert_close(layer.keys(hidden)[:, 1:], k[:, :-1])
    assert (layer.keys(hidden)[:, 0] == 0).all()


def test_with_tied_queries_and_keys_a_context_reads_what_it_wrote_before_any_training():
    """A value written after a context reads back whole under that context's query in a later pass, as one projection
    makes both; with two, an untrained query misses the key."""
    torch.manual_seed(0)
    context, value = torch.randn(1, 1, 16), torch.randn(1, 1, 16)
    reads = {}
    for tied in (True, False):
        layer = DeltaMemory(16, heads=2, key_dim=KEY_DIM, value_dim=VALUE_DIM, key_shift=True, tie_query_key=tied)
        torch.nn.init.normal_(layer.out.weight)
        torch.nn.init.constant_(layer.beta.bias, 20.0)
        _, state, _ = layer(torch.cat([context, value], 1))
        stored = layer.out(layer._queries_keys_values(value)[2].flatten(-2))
        reads[tied] = (layer.read(context, state), stored)

    torch.testing.assert_close(*reads[True])
    assert not torch.allclose(*reads[False], atol=1e-2)


def test_local_attention_starts_at_zero_and_sees_only_its_window():
    torch.manual_seed(0)
    attention = LocalAttention(hidden_size=16, heads=2, head_dim=4, window=3)
    x = torch.randn(2, 9, 16)
    assert (attention(x) == 0).all()

    torch.nn.init.normal_(attention.out.weight)
    changed = x.clone()
    changed[:, 4] += 1.0
    moved = (attention(changed) - attention(x)).abs().amax(dim=(0, 2)) > 1e-6
    assert moved.tolist() == [False] * 4 + [True] * 3 + [False] * 2


def test_with_a_context_window_a_read_needs_only_the_window_before_it():
    torch.manual_seed(0)
    layer = DeltaMemory(hidden_size=16, heads=2, key_dim=KEY_DIM, value_dim=VALUE_DIM, context_window=4)
    torch.nn.init.normal_(layer.out.weight)
    torch.nn.init.normal_(layer.context.out.weight)
    _, state, _ = layer(torch.randn(3, 7, 16))
    later = torch.randn(3, 10, 16)

    whole = layer.read(later, state)

    torch.testing.assert_close(layer.read(later[:, -4:], state)[:, -1], whole[:, -1])
    assert (layer.read(later[:, -1:], state)[:, -1] - whole[:, -1]).abs().amax() > 1e-4
    q = layer.queries(later)
    torch.testing.assert_close(layer.look_up(q[:, 5], state), whole[:, 5])


def test_the_layer_recalls_through_its_output_projection():
    torch.manual_seed(0)
    layer = DeltaMemory(hidden_size=16, heads=2, key_dim=KEY_DIM, value_dim=VALUE_DIM)
    torch.nn.init.normal_(layer.out.weight)
    hidden = torch.randn(3, 7, 16)

    out, _, recalled = layer(hidden, recall=hidden)

    torch.testing.assert_close(recalled, out - hidden)
    with pytest.raises(ValueError, match="writes nothing"):
        layer(hidden, write=False, recall=hidden)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
