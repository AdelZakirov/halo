"""Paraphrased episodes: a rewrite must keep every name and value and say something new, and a rewritten note's value
span must still point at its value."""

import random

from memory.paraphrase import VARIANTS, holds, variants_of
from memory.people import build_episode


def test_a_rewrite_holds_only_when_it_keeps_names_and_values_and_neither_repeats_nor_echoes():
    text, names, values = "Ada Quist lives in Valencia.", ["Ada Quist"], ["Valencia"]
    assert holds("Valencia is where Ada Quist lives.", text, names, values)
    assert holds("Ada Quist calls Valencia home.", text, names, values)
    assert not holds("Ada Quist lives in Valencia", text, names, values)
    assert not holds("Ada Quist lives in Valencia.Ada Quist calls Valencia home.", text, names, values)
    assert not holds("New sentence: Valencia is where Ada Quist lives.", text, names, values)
    assert not holds("Valencia is where Ada lives.", text, names, values)
    assert not holds("Ada Quist calls\nValencia home.", text, names, values)
    assert not holds(None, text, names, values)


def test_a_rewritten_note_keeps_its_value_span_and_each_variant_rewrites_only_its_part():
    episode = build_episode(random.Random(3), 16, "eval")
    notes = [
        f"{note.value} is what this note says, again: {note.text}" if note.value else f"Again: {note.text}"
        for note in episode.notes
    ]
    questions = [f"Tell me: {question.text}" for question in episode.questions]
    variants = variants_of(episode, notes, questions)
    assert set(variants) == set(VARIANTS)
    both = variants["both"].record()
    for note in both["notes"]:
        if "value_span" in note:
            start, end = note["value_span"]
            assert both["session"][start:end] == note["value"]
            assert note["value_span"][0] == note["span"][0]
    assert variants["notes"].questions == episode.questions
    assert variants["questions"].notes == episode.notes
    assert [q.text for q in variants["questions"].questions] == questions
    assert variants["original"] == episode
