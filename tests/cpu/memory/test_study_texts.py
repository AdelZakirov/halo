"""Texts for self-study: a transcript keeps the first whole turns that fit the word budget, a first reply over the
budget gives no text, and a text under the minimum is skipped."""

import random

from memory.study_texts import first_reply, study_texts, transcript

ROW = [
    {"role": "user", "content": "one two three"},
    {"role": "assistant", "content": " four five six seven "},
    {"role": "user", "content": "eight nine"},
]


def test_a_transcript_keeps_the_first_whole_turns_that_fit():
    assert transcript(ROW, 9) == "User: one two three\n\nAssistant: four five six seven"
    assert transcript(ROW, 3) == ""


def test_a_first_reply_over_the_budget_gives_no_text():
    assert first_reply(ROW, 4) == "four five six seven"
    assert first_reply(ROW, 3) == ""
    assert first_reply(ROW[:1], 10) == ""


def test_a_text_under_the_minimum_is_skipped():
    texts = list(study_texts(iter([ROW, ROW[:1]]), random.Random(0), 4, 100))
    assert all(len(text["text"].split()) >= 4 for text in texts)
    assert {text["form"] for text in texts} <= {"transcript", "reply"}
    assert len(list(study_texts(iter([ROW] * 20), random.Random(0), 99, 100))) == 0
