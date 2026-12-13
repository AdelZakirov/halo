"""The network memory: with W_in held still one write sets the read under its key to its value and a later write
under the same key replaces it, W_in moves along the gradient of the write's error with each token's term divided by
the square of its features, and an untrained memory leaves the hidden state as it was while padding writes nothing."""

import torch
import torch.nn.functional as F

from memory.network import NetworkMemory, _apply, network_rule

HEADS, KEY, VALUE, HIDDEN = 2, 8, 4, 16


def _state(batch: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(0)
    return torch.randn(batch, HEADS, HIDDEN, KEY, generator=generator), torch.zeros(batch, HEADS, VALUE, HIDDEN)


def _keys(tokens: int) -> torch.Tensor:
    return F.normalize(torch.randn(1, tokens, HEADS, KEY, generator=torch.Generator().manual_seed(1)), dim=-1)


def test_a_write_sets_the_read_under_its_key_and_a_later_write_replaces_it():
    key = _keys(1).expand(1, 2, HEADS, KEY)
    values = torch.randn(1, 2, HEADS, VALUE, generator=torch.Generator().manual_seed(2))
    beta = torch.ones(1, 2, HEADS)
    reads, _, state = network_rule(key, key, values, beta, torch.zeros(HEADS), _state(), chunk=1)
    torch.testing.assert_close(reads[:, 0], values[:, 0], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(_apply(*state, key[:, :1])[:, 0], values[:, 1], atol=1e-5, rtol=1e-5)


def test_the_first_layer_moves_along_the_gradient_of_the_write_error():
    keys, rate = _keys(3), torch.tensor([0.3, 0.7])
    values = torch.randn(1, 3, HEADS, VALUE, generator=torch.Generator().manual_seed(3))
    beta = torch.rand(1, 3, HEADS, generator=torch.Generator().manual_seed(4))
    w_in, _ = _state()
    w_out = torch.randn(1, HEADS, VALUE, HIDDEN, generator=torch.Generator().manual_seed(5))
    _, _, (moved, _) = network_rule(keys, keys, values, beta, rate, (w_in, w_out), chunk=3)
    start = w_in.clone().requires_grad_()
    error = _apply(start, w_out, keys) - values
    energy = F.silu(torch.einsum("bhnk,bthk->bthn", w_in, keys)).pow(2).sum(-1) + 1e-6
    ((beta / energy)[..., None] * error.pow(2) / 2).sum().backward()
    torch.testing.assert_close(moved, w_in - rate[None, :, None, None] * start.grad)


def test_an_untrained_memory_leaves_the_hidden_state_and_padding_writes_nothing():
    memory = NetworkMemory(32, HEADS, KEY, VALUE, HIDDEN, chunk=4)
    hidden = torch.randn(1, 6, 32)
    out, state, _ = memory(hidden, writes=torch.zeros(1, 6, dtype=torch.bool))
    torch.testing.assert_close(out, hidden)
    for written, empty in zip(state, memory.empty(1), strict=True):
        torch.testing.assert_close(written, empty)
