"""TaskBlockSampler: at every micro-batch all replicas draw rows of one task, no row twice, the same order for the same
seed and epoch; and the evaluation's tallies of disjoint episode shares add up to the scores of all the episodes."""

import pytest

from memory.mini import _added, _scores
from memory.replicas import TaskBlockSampler, task_of
from memory.self_study import STUDY_KIND

BATCH, REPLICAS = 2, 4


def _tasks() -> list[str]:
    # 37 facts and 21 study rows, neither a whole number of blocks of BATCH * REPLICAS.
    return ["facts", STUDY_KIND] * 21 + ["facts"] * 16


def _batches(sampler: TaskBlockSampler) -> list[list[int]]:
    rows = list(sampler)
    assert len(rows) == len(sampler)
    return [rows[start : start + BATCH] for start in range(0, len(rows), BATCH)]


def test_every_micro_batch_holds_one_task_across_the_replicas_and_no_row_twice():
    tasks = _tasks()
    replicas = [_batches(TaskBlockSampler(tasks, BATCH, REPLICAS, rank, seed=3)) for rank in range(REPLICAS)]
    assert len({len(batches) for batches in replicas}) == 1
    for step in zip(*replicas, strict=True):
        assert len({tasks[row] for batch in step for row in batch}) == 1
    drawn = [row for batches in replicas for batch in batches for row in batch]
    assert len(drawn) == len(set(drawn))
    block = BATCH * REPLICAS
    for task in set(tasks):
        mine = sum(tasks[row] == task for row in drawn)
        assert mine == tasks.count(task) // block * block


def test_one_task_shuffles_every_row_and_the_order_follows_seed_and_epoch():
    tasks = ["episode"] * 16
    sampler = TaskBlockSampler(tasks, BATCH, 1, 0, seed=3)
    first = list(sampler)
    assert sorted(first) == list(range(16))
    assert list(TaskBlockSampler(tasks, BATCH, 1, 0, seed=3)) == first
    sampler.set_epoch(1)
    assert list(sampler) != first


def test_a_rank_outside_the_replicas_is_refused():
    with pytest.raises(ValueError, match="replica rank"):
        TaskBlockSampler(_tasks(), BATCH, REPLICAS, REPLICAS, seed=0)


def test_an_episode_with_a_study_question_is_a_study_task():
    assert task_of([{"kind": STUDY_KIND}]) == STUDY_KIND
    assert task_of([{"kind": "once"}, {"kind": "retracted"}]) == "facts"


def test_an_episode_written_in_pieces_is_a_task_of_its_own():
    session = " ".join(["word"] * 10)
    assert task_of([{"kind": "once"}], session, chunk_words=9) == "facts/pieces"
    assert task_of([{"kind": STUDY_KIND}], session, chunk_words=9) == f"{STUDY_KIND}/pieces"
    assert task_of([{"kind": "once"}], session, chunk_words=10) == "facts"
    assert task_of([{"kind": "once"}], session) == "facts"


def test_shares_of_the_episodes_add_up_to_the_scores_of_all():
    share_a = {"hits": {"once": 3, "retracted": 1}, "counts": {"once": 4, "retracted": 2},
               "tokens_right": {"once": 9, "retracted": 2}, "tokens": {"once": 10, "retracted": 4},
               "check_sums": {"read": 5.0}, "check_counts": {"read": 8}}  # fmt: skip
    share_b = {"hits": {"once": 1}, "counts": {"once": 4}, "tokens_right": {"once": 6}, "tokens": {"once": 10},
               "check_sums": {"read": 1.0}, "check_counts": {"read": 2}}  # fmt: skip
    scores = _scores(_added([share_a, share_b]))
    assert scores == {"once": 0.5, "retracted": 0.5, "all": 0.5, "once_tokens": 0.75, "retracted_tokens": 0.5,
                      "read": 0.6}  # fmt: skip
