"""The toy's examples: every answer is what replaying the facts session in order leaves under the asked name."""

import pytest
import torch

from memory.toy import ASK, DEL, KINDS, MEMO, UNKNOWN, build_batch, facts_at, latest, written


def _replay(tokens: list[int]) -> tuple[dict, dict, dict]:
    """Latest value (UNKNOWN once deleted), first value and write count per name, from a facts session's tokens."""
    last, first, writes = {}, {}, {}
    for name, second in zip(tokens[1::2], tokens[2::2], strict=True):
        writes[name] = writes.get(name, 0) + 1
        last[name] = UNKNOWN if second == DEL else second
        if second != DEL:
            first.setdefault(name, second)
    return last, first, writes


@pytest.mark.parametrize("facts", [8, 16, 64])
def test_every_answer_is_the_latest_write_to_its_name(facts):
    batch = build_batch(32, facts, torch.Generator().manual_seed(facts))
    assert (batch.facts[:, 0] == MEMO).all() and (batch.queries[:, 0] == ASK).all()
    assert set(batch.kinds.unique().tolist()) == set(range(len(KINDS)))

    for facts_row, queries, answers, kinds, first_values in zip(
        batch.facts.tolist(),
        batch.queries.tolist(),
        batch.answers.tolist(),
        batch.kinds.tolist(),
        batch.first_values.tolist(),
        strict=True,
    ):
        latest_of, first, writes = _replay(facts_row)
        assert [UNKNOWN if t == DEL else t for t in facts_row[2::2]] == written(torch.tensor([facts_row]))[0].tolist()
        assert [latest_of[n] for n in facts_row[1::2]] == latest(torch.tensor([facts_row]))[0].tolist()
        for name, answer, kind, first_value in zip(queries[1:], answers, kinds, first_values, strict=True):
            assert answer == latest_of.get(name, UNKNOWN)
            if name not in latest_of:
                assert KINDS[kind] == "absent"
            elif latest_of[name] == UNKNOWN:
                assert KINDS[kind] == "deleted"
            else:
                assert KINDS[kind] == ("overwritten" if writes[name] > 1 else "once")
            assert first_value == first.get(name, -1)


def test_a_single_fact_is_asked_about():
    batch = build_batch(4, 1, torch.Generator().manual_seed(0))

    assert ((batch.kinds == KINDS.index("once")).sum(dim=1) == 1).all()


def test_the_curriculum_grows_the_facts_from_one_to_the_full_count():
    assert [facts_at(step, 64, 1000) for step in (1, 250, 500, 1000, 5000)] == [1, 16, 32, 64, 64]
    assert facts_at(1, 64, 0) == 64


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
