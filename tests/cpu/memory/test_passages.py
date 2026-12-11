"""Passage episodes: each passage stands in the notes where its value span says, and every question about it has an
answer that the passage holds; UltraChat passages are whole sentences of plain prose in their length bucket, split
by row; a written message keeps only questions whose answer it holds."""

import random

import pytest

from memory.letters import valid
from memory.passages import LENGTHS, Passage, bucket_of, build_passage_episode, ultrachat_passages

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

SENTENCE = "The quick brown fox jumps over the lazy dog."  # nine words


def _passages() -> dict[int, list[Passage]]:
    detail = (("Which animal did {name} see jump?", "brown fox"),)
    return {
        bucket: [Passage(" ".join([SENTENCE] * (low // 9 + 1)), detail)] for bucket, (low, _) in enumerate(LENGTHS)
    }


def test_each_passage_stands_in_the_notes_and_its_questions_ask_what_it_holds():
    record = build_passage_episode(random.Random(0), 16, "train", _passages(), 4).record()
    passages = {note["person"]: note for note in record["notes"] if note["kind"] == "passage"}
    assert len(passages) == 4
    for note in passages.values():
        first, last = note["value_span"]
        assert record["session"][first:last] == note["value"]
        assert record["session"][first - 1] == " "
    asked = [question for question in record["questions"] if question["attribute"] == "passage"]
    assert (
        sorted(question["kind"] for question in asked)
        == ["passage"] * 4 + ["passage_detail"] * 4 + ["passage_rest"] * 4
    )
    for question in asked:
        value = passages[question["person"]]["value"]
        assert question["person"] in question["text"]
        if question["kind"] == "passage":
            assert question["answer"] == value
        elif question["kind"] == "passage_rest":
            start = question["text"].split('"')[1]
            assert start + " " + question["answer"] == value
        else:
            assert question["answer"] == "brown fox"


def test_more_passages_than_people_with_facts_raise():
    with pytest.raises(ValueError, match="need as many people"):
        build_passage_episode(random.Random(0), 3, "train", _passages(), 2)


def test_ultrachat_passages_are_whole_prose_sentences_in_their_bucket_and_split_by_row(tmp_path):
    prose = " ".join(f"Sentence number {i} has exactly seven words." for i in range(12))
    replies = [
        prose,
        "1. A list item that is long enough to count.\n2. Another item.",
        'He said "quoted words" here, and that makes eleven words.',
        prose.replace("Sentence", "Line"),
    ]
    rows = [[{"role": "user", "content": "hi"}, {"role": "assistant", "content": reply}] for reply in replies]
    pq.write_table(pa.table({"messages": rows}), tmp_path / "train_sft-00000-of-00001.parquet")
    train, eval_ = ultrachat_passages(tmp_path, "train"), ultrachat_passages(tmp_path, "eval")
    texts = [passage.text for found in train.values() for passage in found]
    assert len(texts) == len(LENGTHS) and all(text.startswith("Sentence number 0") for text in texts)
    for bucket, found in train.items():
        assert bucket_of(len(found[0].text.split())) == bucket
        assert found[0].text.endswith("words.")
    assert all(passage.text.startswith("Line") for found in eval_.values() for passage in found)


def test_a_written_message_keeps_only_questions_whose_answer_it_holds():
    message = {
        "text": "I moved to  Bracken Lane with my dog Fennel last Sunday morning.",
        "questions": [
            {"question": "Where did {name} move?", "answer": "Bracken Lane"},
            {"question": "Where did Ada move?", "answer": "Bracken Lane"},
            {"question": "What is {name}'s dog called?", "answer": "Rex"},
            {"question": "What is {name}'s dog called?", "answer": "ennel"},
        ],
    }
    kept = valid(message)
    assert kept["text"] == "I moved to Bracken Lane with my dog Fennel last Sunday morning."
    assert kept["questions"] == [{"question": "Where did {name} move?", "answer": "Bracken Lane"}]
    assert valid(message | {"text": 'I said "hello" to my neighbour on Bracken Lane today.'}) is None
