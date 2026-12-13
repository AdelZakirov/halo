"""Ordinary conversations for memory episodes: only a short first message and reply of the split's rows are kept, and
an episode gets two different ones, one to open its notes and one to be asked."""

import random

import pytest

from memory.chats import MAX_REPLY_CHARS, ultrachat_exchanges, with_chats

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")


def _row(question: str, reply: str) -> list[dict]:
    return [{"role": "user", "content": question}, {"role": "assistant", "content": reply}]


def test_only_short_first_exchanges_of_the_split_are_kept(tmp_path):
    rows = [
        _row("Short question?", "Short reply."),
        _row("Long reply?", "x" * (MAX_REPLY_CHARS + 1)),
        [{"role": "assistant", "content": "Starts with a reply."}, {"role": "user", "content": "Then a question."}],
        _row("Eval question?", "Eval reply."),
        _row("Another question?", "Another reply.") + _row("A second turn?", "Not kept."),
    ]
    pq.write_table(pa.table({"messages": rows}), tmp_path / "train_sft-00000-of-00001.parquet")
    assert ultrachat_exchanges(tmp_path, "train") == [rows[0], rows[4][:2]]
    assert ultrachat_exchanges(tmp_path, "eval") == [rows[3]]


def test_an_episode_gets_two_different_conversations():
    exchanges = [_row(f"Question {i}?", f"Reply {i}.") for i in range(5)]
    for seed in range(20):
        record = with_chats({"session": "Notes."}, random.Random(seed), exchanges)
        assert record["session"] == "Notes." and record["chat"] != record["asked_chat"]
        assert record["chat"] in exchanges and record["asked_chat"] in exchanges
