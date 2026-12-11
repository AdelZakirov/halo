"""The teacher loss: the KL divergence from the teacher at the answer tokens, zero when the model matches it, and a
refusal when the two score different answer tokens; the answer loss of a batch whose self-study questions follow the
teacher and whose other questions their labels."""

import pytest
import torch
import torch.nn.functional as F

from memory.mini import answer_loss, taught_rows, teacher_loss
from memory.self_study import STUDY_KIND

VOCAB = 7


def _case():
    torch.manual_seed(0)
    logits = torch.randn(2, 3, VOCAB)
    targets = torch.tensor([[1, 2, -100], [-100, 4, 5]])
    labelled = targets != -100
    teacher = torch.randn(int(labelled.sum()), VOCAB).log_softmax(-1)
    return logits, targets, teacher, targets[labelled]


def test_the_loss_is_the_mean_kl_from_the_teacher_over_answer_tokens():
    logits, targets, teacher, tokens = _case()
    loss, top = teacher_loss(logits, targets, teacher, tokens)
    model = logits[targets != -100].log_softmax(-1)
    expected = (teacher.exp() * (teacher - model)).sum(-1).mean()
    torch.testing.assert_close(loss, expected)
    assert top.tolist() == (model.argmax(-1) == teacher.argmax(-1)).tolist()


def test_a_model_that_matches_the_teacher_has_zero_loss():
    logits, targets, _, tokens = _case()
    teacher = F.log_softmax(logits[targets != -100], -1)
    loss, top = teacher_loss(logits, targets, teacher, tokens)
    torch.testing.assert_close(loss, torch.tensor(0.0), atol=1e-6, rtol=0)
    assert top.all()


def test_different_answer_tokens_are_refused():
    logits, targets, teacher, tokens = _case()
    with pytest.raises(ValueError, match="same answers"):
        teacher_loss(logits, targets, teacher, tokens.flip(0))


def test_the_targets_pick_the_taught_questions():
    kinds = [STUDY_KIND, "once", STUDY_KIND, "retracted"]
    assert taught_rows(kinds, "labels").tolist() == [False] * 4
    assert taught_rows(kinds, "teacher").tolist() == [True] * 4
    assert taught_rows(kinds, "teacher_for_study").tolist() == [True, False, True, False]


def test_a_mixed_batch_sums_the_teachers_kl_on_its_taught_rows_and_the_cross_entropy_on_the_rest():
    torch.manual_seed(1)
    logits = torch.randn(3, 3, VOCAB)
    targets = torch.tensor([[1, 2, -100], [3, -100, -100], [-100, 4, 5]])
    taught = torch.tensor([True, False, True])
    labelled = targets[taught] != -100
    teacher = (torch.randn(int(labelled.sum()), VOCAB).log_softmax(-1), targets[taught][labelled])
    loss, top = answer_loss(logits, targets, taught, teacher)
    kl, kl_top = teacher_loss(logits[taught], targets[taught], *teacher)
    ce = F.cross_entropy(logits[1], targets[1], ignore_index=-100)
    torch.testing.assert_close(loss, kl + ce)
    assert top.tolist() == kl_top.tolist() and len(top) == 4


def test_an_untaught_batch_is_cross_entropy_and_a_taught_one_the_teachers_kl():
    logits, targets, teacher, tokens = _case()
    loss, top = answer_loss(logits, targets, torch.zeros(2, dtype=torch.bool), None)
    torch.testing.assert_close(loss, F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=-100))
    assert top is None
    loss, _ = answer_loss(logits, targets, torch.ones(2, dtype=torch.bool), (teacher, tokens))
    torch.testing.assert_close(loss, teacher_loss(logits, targets, teacher, tokens)[0])
    with pytest.raises(ValueError, match="teacher"):
        answer_loss(logits, targets, torch.ones(2, dtype=torch.bool), None)
