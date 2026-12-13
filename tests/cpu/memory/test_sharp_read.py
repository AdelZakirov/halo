"""A sharpened query reads what the delta memory stored under its nearest written key, not a blend of every value."""

import pytest
import torch
import torch.nn.functional as F

from memory.delta import delta_rule
from memory.mini import join_banks, sharpen_queries

pytestmark = pytest.mark.cpu


def test_a_sharp_query_reads_its_nearest_keys_value():
    torch.manual_seed(0)
    heads, key_dim, value_dim, stored = 2, 16, 8, 6
    # Orthonormal keys, so that each write leaves the others' values in place.
    keys = torch.linalg.qr(torch.randn(heads, key_dim, stored)).Q.permute(2, 0, 1)[None]
    values = torch.randn(1, stored, heads, value_dim)
    beta = torch.ones(1, stored, heads)
    _, _, state = delta_rule(keys, keys, values, beta)
    # A query near the third key, with every other key's share in it: a plain read blends their values in.
    query = F.normalize(keys[:, 2:3] + 0.6 * keys.sum(1, keepdim=True), dim=-1)
    sharp = sharpen_queries(query, keys, torch.zeros(1, stored), torch.tensor([0]), 1e4)
    plain_read = torch.einsum("bhvk,bthk->bthv", state, query)
    sharp_read = torch.einsum("bhvk,bthk->bthv", state, sharp)
    torch.testing.assert_close(sharp, keys[:, 2:3])
    torch.testing.assert_close(sharp_read, values[:, 2:3], atol=1e-4, rtol=1e-4)
    assert (plain_read - values[:, 2:3]).abs().max() > 0.1


def test_only_candidate_keys_are_mixed_and_a_row_without_any_keeps_its_query():
    torch.manual_seed(1)
    keys = F.normalize(torch.randn(2, 4, 1, 8), dim=-1)
    query = keys[:, :1].clone()
    log_weights = torch.tensor([[float("-inf"), 0.0, float("-inf"), float("-inf")], [float("-inf")] * 4])
    sharp = sharpen_queries(query, keys, log_weights, torch.tensor([0, 1]), 1e4)
    torch.testing.assert_close(sharp[0], keys[0, 1:2])
    torch.testing.assert_close(sharp[1], query[1])


def test_join_banks_puts_each_episodes_pieces_in_order_and_drops_unwritten_tokens():
    keys = torch.arange(2 * 3 * 1 * 2, dtype=torch.float).view(2, 3, 1, 2)
    first = (torch.tensor([0, 1]), keys, torch.tensor([[0.0, float("-inf"), -1.0], [-2.0, -3.0, float("-inf")]]))
    second = (torch.tensor([1]), keys[:1] + 100, torch.tensor([[-4.0, float("-inf"), float("-inf")]]))
    joined, log_weights = join_banks([first, second], 2)
    torch.testing.assert_close(joined[0, :2], keys[0, [0, 2]])
    torch.testing.assert_close(joined[1, :3], torch.cat([keys[1, :2], keys[0, :1] + 100]))
    torch.testing.assert_close(log_weights, torch.tensor([[0.0, -1.0, float("-inf")], [-2.0, -3.0, -4.0]]))


def test_a_sharp_read_backward_is_finite_where_tokens_write_nothing():
    torch.manual_seed(2)
    keys = F.normalize(torch.randn(1, 5, 2, 8), dim=-1).requires_grad_()
    logits = torch.randn(1, 5, 2, requires_grad=True)
    writes = torch.tensor([[True, True, False, True, False]])
    log_strength = (F.logsigmoid(logits).logsumexp(-1) - torch.log(torch.tensor(2.0))).masked_fill(~writes, -torch.inf)
    bank, log_weights = join_banks([(torch.tensor([0]), keys, log_strength)], 1)
    query = F.normalize(torch.randn(1, 3, 2, 8), dim=-1)
    sharpen_queries(query, bank, log_weights, torch.tensor([0]), 30.0).sum().backward()
    assert torch.isfinite(keys.grad).all() and torch.isfinite(logits.grad).all()
    assert keys.grad[0, [2, 4]].abs().sum() == 0


def test_with_a_floor_a_query_no_key_matches_keeps_itself_and_one_that_matches_moves():
    torch.manual_seed(3)
    basis = torch.linalg.qr(torch.randn(16, 5)).Q.T  # five orthonormal directions
    keys = basis[:4, None][None]  # [1 episode, 4 written, 1 head, 16]
    query = torch.stack([basis[4], 0.8 * basis[1] + 0.6 * basis[4]])[None, :, None]  # [1, 2 tokens, 1 head, 16]
    sharp = sharpen_queries(query, keys, torch.zeros(1, 4), torch.tensor([0]), 100.0, floor=0.5)
    torch.testing.assert_close(sharp[0, 0], query[0, 0], atol=1e-4, rtol=0)
    torch.testing.assert_close(sharp[0, 1], keys[0, 1], atol=1e-4, rtol=0)
