"""The plain-English memory episodes: every answer and kind follows from replaying the first session in order, and the
train and eval splits share no name and no template."""

import random

import pytest

from memory.people import (
    ATTRIBUTES,
    FILLERS,
    GENERIC_RETRACTIONS,
    KINDS,
    MENTIONS,
    UNKNOWN,
    build_episode,
    names_of,
    split_of,
)

FACTS = (1, 4, 16, 64)


def _replay(record: dict) -> dict:
    """The answer and kind each question should have, from the notes alone."""
    stored, edited = {}, set()
    for note in record["notes"]:
        key = (note["person"], note["attribute"])
        if note["kind"] == "state":
            assert key not in stored, f"{key} stated twice"
            stored[key] = note["value"]
        elif note["kind"] in ("change", "retraction"):
            assert key in stored, f"{key} edited before it was stated"
            stored[key], edited = note["value"], edited | {key}
    expected = {}
    for question in record["questions"]:
        key = (question["person"], question["attribute"])
        if key not in stored:
            kind = "absent_attribute" if question["person"] in record["session"] else "absent_person"
            expected[key] = (UNKNOWN, kind)
        elif stored[key] is None:
            expected[key] = (UNKNOWN, "retracted")
        else:
            expected[key] = (stored[key], "overwritten" if key in edited else "once")
    return expected


@pytest.mark.parametrize("split", ["train", "eval"])
@pytest.mark.parametrize("facts", FACTS)
def test_every_answer_is_what_the_session_left(split, facts):
    rng = random.Random(0)
    for _ in range(50):
        record = build_episode(rng, facts, split).record()
        expected = _replay(record)
        got = {(q["person"], q["attribute"]): (q["answer"], q["kind"]) for q in record["questions"]}
        assert got == expected
        kinds = [note["kind"] for note in record["notes"]]
        assert kinds.count("state") == facts
        assert kinds.count("change") + kinds.count("retraction") == facts // 4
        asked = [q["kind"] for q in record["questions"]]
        assert sum(kind in ("once", "overwritten", "retracted") for kind in asked) == max(1, facts // 2)
        assert asked.count("absent_person") == max(1, facts // 8)
        assert set(asked) <= set(KINDS)


@pytest.mark.parametrize("facts", FACTS)
def test_spans_point_at_the_note_and_its_value(facts):
    record = build_episode(random.Random(1), facts, "train").record()
    for note in record["notes"]:
        start, end = note["span"]
        assert record["session"][start:end].endswith(".")
        if note["kind"] in ("state", "change"):
            start, end = note["value_span"]
            assert record["session"][start:end] == note["value"]
        else:
            assert "value_span" not in note


def test_all_kinds_appear():
    rng = random.Random(2)
    asked = {q["kind"] for _ in range(20) for q in build_episode(rng, 16, "train").record()["questions"]}
    assert asked == set(KINDS)


def test_splits_share_no_name_and_no_template():
    train, held_out = names_of("train"), names_of("eval")
    assert not {name.split()[0] for name in train} & {name.split()[0] for name in held_out}
    assert not {name.split()[1] for name in train} & {name.split()[1] for name in held_out}
    lists = [FILLERS, MENTIONS, GENERIC_RETRACTIONS]
    for spec in ATTRIBUTES.values():
        lists += [spec.states, spec.changes, spec.retractions, spec.questions]
    for templates in lists:
        assert len(templates) >= 4
        assert split_of(templates, "train") and split_of(templates, "eval")
        assert not set(split_of(templates, "train")) & set(split_of(templates, "eval"))


@pytest.mark.parametrize("split", ["train", "eval"])
def test_questions_use_their_split_only(split):
    rng = random.Random(3)
    for _ in range(20):
        for question in build_episode(rng, 16, split).record()["questions"]:
            templates = split_of(ATTRIBUTES[question["attribute"]].questions, split)
            assert question["text"] in {template.format(name=question["person"]) for template in templates}
            assert question["person"] in names_of(split)


def test_the_same_seed_gives_the_same_episode():
    assert build_episode(random.Random(4), 16, "eval") == build_episode(random.Random(4), 16, "eval")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


@pytest.mark.parametrize("split", ["train", "eval"])
def test_each_split_states_and_changes_every_attribute_with_the_value_before_the_name(split):
    for attribute, spec in ATTRIBUTES.items():
        for templates in (spec.states, spec.changes):
            assert any(t.index("{value}") < t.index("{name}") for t in split_of(templates, split)), attribute
    rng = random.Random(5)
    first = set()
    for _ in range(100):
        record = build_episode(rng, 16, split).record()
        for note in record["notes"]:
            if "value_span" in note:
                begin, end = note["span"]
                if note["value_span"][0] < record["session"].index(note["person"], begin, end):
                    first.add((note["kind"], note["attribute"]))
    assert first == {(kind, attribute) for kind in ("state", "change") for attribute in ATTRIBUTES}
