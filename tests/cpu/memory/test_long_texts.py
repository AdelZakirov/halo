"""Long texts: a text is cut at a paragraph boundary (a one-paragraph text at a sentence) to its bucket; a row goes to
the most needed bucket it can fill; a work falls in one split whatever its source; parquet row groups are read over
range requests without rows that lack a value; markdown, book and meeting sources keep only their own text."""

import argparse
import io
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import pyarrow as pa
import pyarrow.parquet as pq

from memory.domain_texts import RowsClient, bucket_of, bucket_text, word_count
from memory.long_texts import (
    BUCKETS,
    LongSource,
    book_excerpt,
    cut,
    is_split_row,
    line_text,
    meeting_turns,
    opening,
    plain_markdown,
    read_rows,
    row_groups,
    source_texts,
)


def _paragraphs(count: int, words: int, tag: str = "p") -> str:
    return "\n\n".join(" ".join(f"{tag}{index}w{word}." for word in range(words)) for index in range(count))


def test_cut_keeps_whole_paragraphs_and_cuts_one_paragraph_at_a_sentence():
    text = "One two three.\n\nFour five. Six seven eight."
    assert cut(text, 3) == "One two three."
    assert cut(text, 7) == "One two three."
    assert cut(text, 8) == text
    assert cut("First one. Second sentence here.", 4) == "First one."
    assert cut("A sentence of five words.", 4) == ""
    assert cut("Too long a paragraph.\n\nShort.", 2) == ""


def test_buckets_cover_their_ranges():
    words = (1499, 1500, 3000, 3001, 8000, 8001, 20000, 20001, 40000, 40001)
    assert [bucket_of(count, BUCKETS) for count in words] == [
        None,
        "1.5k-3k",
        "1.5k-3k",
        "3k-8k",
        "3k-8k",
        "8k-20k",
        "8k-20k",
        "20k-40k",
        "20k-40k",
        None,
    ]


def test_a_long_row_goes_to_the_most_needed_bucket_it_can_fill_cut_at_a_paragraph():
    book = {"text": _paragraphs(500, 100)}  # 50,000 words in paragraphs of 100

    def render(row, max_words):
        return cut(row["text"], max_words)

    need = Counter({"1.5k-3k": 1, "3k-8k": 2, "8k-20k": 0, "20k-40k": 5})
    name, text = bucket_text(render, book, need, random.Random(0), set(), BUCKETS)
    assert name == "20k-40k" and word_count(text) == 40000 and text.endswith("p399w99.")
    short = {"text": _paragraphs(20, 100)}  # 2,000 words: fills 1.5k-3k only
    assert bucket_text(render, short, need, random.Random(0), set(), BUCKETS)[0] == "1.5k-3k"
    assert bucket_text(render, {"text": _paragraphs(10, 100)}, need, random.Random(0), set(), BUCKETS) is None


def _args(split: str, seed: int = 0) -> argparse.Namespace:
    return argparse.Namespace(split=split, seed=seed, workers=2)


def test_a_work_falls_in_one_split_whatever_its_source_and_follows_the_seed():
    by_title = LongSource("a", "default", "train", line_text, work=lambda row: row["title"])
    by_opening = LongSource("b", "default", "train", line_text)
    rows = [{"title": f"Book {index}"} for index in range(400)]
    evals = {row["title"] for row in rows if is_split_row(by_title, "books", row, "", _args("eval"))}
    trains = {row["title"] for row in rows if is_split_row(by_title, "books", row, "", _args("train"))}
    assert not evals & trains and len(evals | trains) == 400 and 20 < len(evals) < 80
    other_source = LongSource("c", "default", "train", line_text, work=lambda row: row["title"])
    assert evals == {row["title"] for row in rows if is_split_row(other_source, "books", row, "x", _args("eval"))}
    assert evals != {row["title"] for row in rows if is_split_row(by_title, "books", row, "", _args("eval", 1))}
    text = _paragraphs(30, 100)
    assert is_split_row(by_opening, "books", {}, text, _args("eval")) == is_split_row(
        by_opening, "books", {}, text + "\n\nMore.", _args("eval")
    )


class _LocalFiles(RowsClient):
    """A client whose parquet files are byte strings in memory, read by range as the Hub's would be."""

    def __init__(self, files: dict[str, bytes]):
        super().__init__(None)
        self.files = files

    def parquet_files(self, source):
        return [{"url": url, "size": len(data)} for url, data in self.files.items()]

    def byte_range(self, url, start, stop):
        return self.files[url][start:stop]


def _parquet(rows: list[dict], group_rows: int) -> bytes:
    buffer = io.BytesIO()
    pq.write_table(pa.Table.from_pylist(rows), buffer, row_group_size=group_rows)
    return buffer.getvalue()


def test_row_groups_are_read_by_range_without_rows_that_lack_a_value():
    rows = [{"text": f"text {index}", "extra": index} for index in range(9)] + [{"text": None, "extra": 9}]
    client = _LocalFiles({"one.parquet": _parquet(rows, 4)})
    source = LongSource("d", "default", "train", line_text)
    groups = list(row_groups(client, source, random.Random(0)))
    assert sorted(index for _, _, index in groups) == [0, 1, 2]
    read = [row for group in groups for row in read_rows(client, source.columns, group)]
    assert sorted(row["text"] for row in read) == sorted(f"text {index}" for index in range(9))
    assert all(set(row) == {"text"} for row in read)


def test_train_and_eval_texts_never_share_a_work_and_respect_the_row_group_cap():
    rows = [{"text": _paragraphs(5 + index % 30, 100, tag=f"d{index}x")} for index in range(300)]
    client = _LocalFiles({"a.parquet": _parquet(rows[:150], 50), "b.parquet": _parquet(rows[150:], 50)})
    source = LongSource("e", "default", "train", line_text, per_page=4)
    texts = {}
    with ThreadPoolExecutor(2) as pool:
        for split in ("train", "eval"):
            need = Counter(dict.fromkeys(BUCKETS, 10))
            found = source_texts(client, pool, "docs", source, 30, need, openings=set(), args=_args(split))
            texts[split] = [text for _, text in found]
            assert all(bucket_of(word_count(text), BUCKETS) for text in texts[split])
    assert len(texts["train"]) == 6 * 4 and 0 < len(texts["eval"]) <= 6 * 4  # six row groups of 50 rows
    assert not {opening(text) for text in texts["train"]} & {opening(text) for text in texts["eval"]}


def test_markdown_keeps_its_own_text_before_the_back_matter():
    text = (
        '## 1 Introduction\n\nCells **divide** [@a; @b]. See [Figure 1](#fig1){ref-type="fig"} and CD4^+^ cells'
        "<EMAIL_ADDRESS>They grow \\#1.\n\n::: {#fig1 .fig}\n###### A figure\nCaption.\n:::\n\n## References\n\nA. B."
    )
    assert plain_markdown(text).strip() == "1 Introduction\n\nCells divide. See Figure 1 and CD4+ cells. They grow #1."


def test_a_book_excerpt_skips_the_front_matter_and_the_gutenberg_end():
    body = "\n\n".join(f"Line {index} of\nparagraph {index}." for index in range(40))
    row = {"short_book_title": "A Tale by Someone", "publication_date": 1900}
    row["text"] = f"{body}\n\nEnd of the Project Gutenberg EBook of A Tale\n\nLicense text."
    excerpt = book_excerpt(row, 1000)
    assert excerpt.startswith("Book: A Tale by Someone\nPublished: 1900\n\nLine 4 of paragraph 4.")
    assert excerpt.endswith("Line 39 of paragraph 39.")


def test_meeting_turns_split_at_speakers_and_drop_noise():
    row = {
        "input": "A B: Hi there. {vocalsound} C: Hello. A B: {vocalsound} . C: Ready? A B: Yes {gap} . C: Go. Note: x"
    }
    assert meeting_turns(row, 100) == "A B: Hi there.\n\nC: Hello.\n\nC: Ready?\n\nA B: Yes.\n\nC: Go. Note: x"
