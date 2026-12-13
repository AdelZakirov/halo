"""Domain texts: a text is cut at a paragraph, then a sentence, boundary to its bucket's most words; a row goes to the
bucket that most needs texts among those it can fill; train and eval pages never meet; rows of one 10-K filing merge
up to the longest bucket; chats keep a reply; wikiHow steps pair with their paragraphs; a row the API truncated is
dropped."""

import random
from collections import Counter

from memory.domain_texts import (
    BUCKETS,
    LONGEST,
    RowsClient,
    Source,
    bucket_of,
    bucket_text,
    chat_text,
    clean,
    cut_at_sentence,
    even_split,
    fit,
    is_music_article,
    split_pages,
    ten_k_filings,
    unwrap_command,
    wikihow_steps,
    word_count,
)


def test_clean_keeps_one_blank_line_and_no_trailing_spaces():
    assert clean("  a  \r\nb\r\n\r\n\r\n\n  c\t\n") == "a\nb\n\n  c"


def test_fit_keeps_whole_paragraphs_then_whole_sentences():
    text = "One two three.\n\nFour five. Six seven eight. Nine ten."
    assert fit(text, 3) == "One two three."
    assert fit(text, 6) == "One two three.\n\nFour five."
    assert fit(text, 9) == "One two three.\n\nFour five. Six seven eight."
    assert fit(text, 100) == text
    assert fit("A sentence of five words.", 4) == ""
    assert cut_at_sentence("First one. Second sentence here.", 2) == "First one."


def test_buckets_cover_their_ranges_and_split_evenly():
    assert [bucket_of(words) for words in (19, 20, 80, 81, 300, 301, 600, 601, 1000, 1001)] == [
        None,
        "short",
        "short",
        "medium",
        "medium",
        "long",
        "long",
        "very_long",
        "very_long",
        None,
    ]
    assert even_split(30, 4) == [8, 8, 7, 7] and sum(even_split(800, 4)) == 800


def _words(count: int) -> str:
    return " ".join(f"w{index}." for index in range(count))


def test_a_row_goes_to_the_most_needed_bucket_it_can_fill():
    long_row, short_row = {"text": _words(2000)}, {"text": _words(50)}

    def render(row, max_words):
        return fit(row["text"], max_words)

    need = Counter({"short": 1, "medium": 5, "long": 2, "very_long": 0})
    name, text = bucket_text(render, long_row, need, random.Random(0), set())
    assert name == "medium" and word_count(text) == BUCKETS["medium"][1]
    assert bucket_text(render, short_row, need, random.Random(0), set())[0] == "short"
    assert bucket_text(render, {"text": _words(10)}, need, random.Random(0), set()) is None
    seen = {fit(long_row["text"], BUCKETS["medium"][1])}
    assert bucket_text(render, long_row, need, random.Random(0), seen)[0] == "long"


def test_train_and_eval_pages_never_meet_and_follow_the_seed():
    train, evaluation = (split_pages("data/set/train", 50_000, split, seed=3) for split in ("train", "eval"))
    assert not set(train) & set(evaluation) and sorted(train + evaluation) == list(range(500))
    assert 20 < len(evaluation) < 80
    assert split_pages("data/set/train", 50_000, "eval", seed=4) != evaluation
    assert split_pages("other/set/train", 50_000, "eval", seed=3) != evaluation


def test_ten_k_rows_merge_per_filing_up_to_the_longest_bucket():
    long_passage = _words(LONGEST - 3)
    rows = [
        {"ticker": "A", "filing": "2023_10K", "context": "Revenue  grew."},
        {"ticker": "A", "filing": "2023_10K", "context": "Revenue grew."},
        {"ticker": "A", "filing": "2023_10K", "context": "Costs fell."},
        {"ticker": "A", "filing": "2023_10K", "context": long_passage},
        {"ticker": "B", "filing": "2023_10K", "context": "Margins held."},
    ]
    assert [row["passages"] for row in ten_k_filings(rows)] == [
        ["Revenue grew.", "Costs fell."],
        [long_passage],
        ["Margins held."],
    ]


def test_a_chat_keeps_user_and_assistant_turns_and_needs_a_reply():
    messages = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Hi there"},
        {"role": "assistant", "content": " Hello. "},
    ]
    assert chat_text(messages, 10) == "User: Hi there\n\nAssistant: Hello."
    assert chat_text(messages, 3) == ""


def test_wikihow_steps_pair_with_their_paragraphs():
    row = {
        "title": "How to Boil Water2",
        "headline": "\nFill a pot.,\nHeat it.",
        "text": " Use cold water.It boils faster.;\n, Turn the stove on high.",
    }
    assert wikihow_steps(row, 100) == (
        "How to Boil Water\n\n1. Fill a pot.\nUse cold water. It boils faster.\n\n2. Heat it.\nTurn the stove on high."
    )


def test_boxed_answers_and_music_articles():
    assert unwrap_command(r"so $\boxed{\frac{1}{2}}$.", "boxed") == r"so $\frac{1}{2}$."
    assert is_music_article({"title": "Blue (Joni Mitchell album)", "text": "Blue is a record."})
    assert is_music_article({"title": "X", "text": "X is an American rock band from Ohio. It formed in 1990."})
    assert not is_music_article({"title": "Y", "text": "Y is a town in Ohio. It has a band."})


class _TruncatingAPI(RowsClient):
    def _get(self, path, **params):
        assert path == "rows" and params["offset"] == 200
        rows = [{"text": "whole"}, {"text": "cut"}, {"text": "also whole"}]
        return {"rows": [{"row": row, "truncated_cells": ["text"] * (row["text"] == "cut")} for row in rows]}


def test_a_page_drops_rows_the_api_truncated():
    source = Source("data/set", "default", "train", lambda row, max_words: row["text"])
    assert _TruncatingAPI(None).page(source, 2) == [{"text": "whole"}, {"text": "also whole"}]
