"""The gate policy loss raises the chance of the draw that answered better among a question's copies, charges for
open tokens, and moves nothing when every copy scored alike."""

import pytest
import torch

from memory.mini import gate_policy_loss

pytestmark = pytest.mark.cpu


def _copies(answer_logit_of_copy: list[float], drawn_of_copy: list[float], gate_value: float = 0.5):
    """Two-token rows, one copy of one question each: the first token predicts the labelled second, whose logit the
    copy sets; each copy drew `drawn` at the first token under a gate of gate_value at every token, one memory call."""
    rows = len(answer_logit_of_copy)
    logits = torch.zeros(rows, 1, 3)
    logits[:, 0, 1] = torch.tensor(answer_logit_of_copy)
    targets = torch.ones(rows, 1, dtype=torch.long)
    labels = torch.tensor([[-100, 1]] * rows)
    gate = torch.full((rows, 2), gate_value, requires_grad=True)
    drawn = torch.zeros(rows, 2)
    drawn[:, 0] = torch.tensor(drawn_of_copy)
    return logits, targets, labels, gate, drawn


def test_the_better_answered_draw_gains_chance():
    logits, targets, labels, gate, drawn = _copies([4.0, 0.0], [1.0, 0.0])
    loss, open_share = gate_policy_loss(logits, targets, labels, [gate], [drawn], samples=2, open_cost=0.0)
    loss.backward()
    # Copy 0 opened its first token and answered better: descending the loss raises that token's gate; copy 1 kept
    # it closed and answered worse: descending lowers its chance of staying closed, raising its gate too.
    assert gate.grad[0, 0] < 0 and gate.grad[1, 0] < 0
    torch.testing.assert_close(open_share, torch.tensor([0.5, 0.0]))


def test_open_tokens_cost_when_the_answers_tie():
    logits, targets, labels, gate, drawn = _copies([2.0, 2.0], [1.0, 0.0])
    loss, _ = gate_policy_loss(logits, targets, labels, [gate], [drawn], samples=2, open_cost=1.0)
    loss.backward()
    assert gate.grad[0, 0] > 0  # the copy that opened lost reward: its gate falls


def test_equal_rewards_move_nothing():
    logits, targets, labels, gate, drawn = _copies([2.0, 2.0], [1.0, 1.0])
    loss, _ = gate_policy_loss(logits, targets, labels, [gate], [drawn], samples=2, open_cost=0.5)
    loss.backward()
    assert loss.item() == 0.0
    assert gate.grad.abs().amax() == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
