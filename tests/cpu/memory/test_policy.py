"""Offline GRPO on memory episodes: the reward pays the answer and less for guesses, fragments or a refusal; each
question's sampled replies off their mean become policy rows labelled with the reply as sampled, carrying their
advantage and log-probabilities, and never feed the read or match checks; the clipped policy loss stops the gradient
of a token whose ratio has moved past the clip in its advantage's direction. Needs Mini's tokenizer in the local
Hugging Face cache for the batch tests."""

import random

import pytest
import torch

from memory.chat import ANSWER_CLOSE, build_batch, policy_rows
from memory.mini import policy_loss
from memory.people import UNKNOWN, build_episode
from memory.rollout_episodes import split_by_rows
from memory.scoring import reward
from memory.slots import insert_fill

transformers = pytest.importorskip("transformers")


@pytest.fixture(scope="module")
def tokenizer():
    try:
        return transformers.AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini", local_files_only=True)
    except OSError:
        pytest.skip("Inkling-2-Mini's tokenizer is not in the local cache")


def test_the_reward_pays_the_answer_and_less_for_guesses_and_fragments():
    assert reward("Valencia.", "Valencia") == 1.0
    assert reward("Valencia, Lisbon or Porto", "Valencia") < 0.6
    assert reward("Kestrel", "Kestrel Labs and Partners") < 0.5
    assert reward("I don't know.", "Valencia") == 0.0
    assert reward("Lisbon", "Valencia") == 0.0
    assert reward("I don't know.", UNKNOWN) == 1.0
    assert reward("Valencia", UNKNOWN) == 0.0


def test_the_policy_rows_are_the_samples_off_their_mean():
    question = {"samples": [{"reply": r, "reward": w, "old_log_probs": [0.0]} for r, w in (("a", 1.0), ("b", 0.0),
                                                                                            ("c", 0.5))]}  # fmt: skip
    assert [(reply, advantage) for reply, advantage, _ in policy_rows(question)] == [("a", 0.5), ("b", -0.5)]
    assert policy_rows({"samples": [{"reply": "a", "reward": 1.0, "old_log_probs": [0.0]}] * 3}) == []
    assert policy_rows({}) == []


def _sampled(tokenizer, records: list[dict]) -> list[dict]:
    """The records with two samples on each question: the answer (reward 1) and a reply no question answers (reward 0), each with
    made-up log-probabilities, one per labelled token."""
    for record in records:
        for question in record["questions"]:
            samples = []
            for said, earned in ((" " + question["answer"], 1.0), (" Zzyzx Qwerty", 0.0)):
                count = len(tokenizer(said + ANSWER_CLOSE, add_special_tokens=False)["input_ids"])
                samples.append({"reply": said, "reward": earned, "old_log_probs": [-0.5 - i for i in range(count)]})
            question["samples"] = samples
    return records


def test_the_batch_asks_each_sample_as_a_policy_row(tokenizer):
    rng = random.Random(0)
    plain = [build_episode(rng, 8, "train").record() for _ in range(2)]
    rng = random.Random(0)
    records = _sampled(tokenizer, [build_episode(rng, 8, "train").record() for _ in range(2)])
    gold, batch = build_batch(tokenizer, plain, "memory"), build_batch(tokenizer, records, "memory")
    questions = sum(len(record["questions"]) for record in records)
    assert len(batch.policy) == 3 * questions and int(batch.policy.sum()) == 2 * questions
    assert torch.equal(batch.read_targets, gold.read_targets) and torch.equal(batch.match_targets, gold.match_targets)
    row = 0
    for record in records:
        for question in record["questions"]:
            assert not batch.policy[row]
            for offset, sample in enumerate(question["samples"], 1):
                labels = batch.labels[row + offset]
                assert batch.policy[row + offset]
                assert tokenizer.decode(labels[labels != -100]) == sample["reply"] + ANSWER_CLOSE
                assert batch.advantages[row + offset] == sample["reward"] - 0.5
                assert batch.old_log_probs[row + offset][labels != -100].tolist() == sample["old_log_probs"]
            row += 3


def test_the_sampled_log_probabilities_stay_on_their_tokens_where_the_vectors_go_in(tokenizer):
    records = _sampled(tokenizer, [build_episode(random.Random(2), 4, "train").record()])
    batch = build_batch(tokenizer, records, "memory")
    labels = insert_fill(batch.labels, batch.question_content, 3, -100)
    old = insert_fill(batch.old_log_probs, batch.question_content, 3, 0.0)
    assert old.dtype == torch.float
    for row in batch.policy.nonzero().squeeze(-1).tolist():
        assert old[row][labels[row] != -100].tolist() == batch.old_log_probs[row][batch.labels[row] != -100].tolist()


def test_a_sample_whose_log_probabilities_do_not_fit_its_tokens_is_refused(tokenizer):
    records = _sampled(tokenizer, [build_episode(random.Random(1), 4, "train").record()])
    records[0]["questions"][0]["samples"][0]["old_log_probs"].append(-1.0)
    with pytest.raises(ValueError, match="log-probabilities"):
        build_batch(tokenizer, records, "memory")


def _gradient(logit: float, old: float, advantage: float) -> float:
    """The policy loss's gradient on the sampled token's logit, of a two-token vocabulary whose other logit is 0."""
    logits = torch.tensor([[[logit, 0.0]]], requires_grad=True)
    loss, _ = policy_loss(logits, torch.tensor([[0]]), torch.tensor([[old]]), torch.tensor([advantage]), 0.2)
    loss.backward()
    return float(logits.grad[0, 0, 0])


def test_the_clip_stops_a_token_that_moved_past_it_toward_its_advantage():
    log_prob = float(torch.tensor([0.0, 0.0]).log_softmax(-1)[0])
    assert _gradient(0.0, log_prob, 1.0) < 0  # at ratio 1 the loss raises a good token
    assert _gradient(0.0, log_prob, -1.0) > 0  # and lowers a bad one
    assert _gradient(1.0, log_prob, 1.0) == 0  # ratio 1.46 > 1.2: a good token raised past the clip stops
    assert _gradient(-1.0, log_prob, -1.0) == 0  # ratio 0.54 < 0.8: a bad token lowered past the clip stops
    assert _gradient(-1.0, log_prob, 1.0) < 0  # a good token that fell still gets raised


def test_an_episode_is_cut_by_its_rows_and_keeps_its_questions_in_order():
    def question(name: str, rewards: list[float]) -> dict:
        return {"text": name, "samples": [{"reply": "r", "reward": r, "old_log_probs": [0.0]} for r in rewards]}

    # Rows: 1 + the samples off their mean, so 3, 1, 5 and 3.
    questions = [
        question("a", [1.0, 0.0]),
        question("b", [1.0, 1.0]),
        question("c", [1, 0, 1, 0]),
        question("d", [0, 1]),
    ]
    record = {"session": "s", "notes": ["n"], "questions": questions}
    parts = split_by_rows(record, 4)
    assert [[q["text"] for q in part["questions"]] for part in parts] == [["a", "b"], ["c"], ["d"]]
    assert all(part["session"] == "s" and part["notes"] == ["n"] for part in parts)
    assert split_by_rows(record, 100) == [record]
