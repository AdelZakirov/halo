"""Long texts (1,500 to 40,000 words) for memory training from many domains, read from the parquet files the Hugging
Face datasets-server lists for each source, one row group at a time over HTTP range requests, so no cell is truncated.
A text is cut at a paragraph boundary to its length bucket. A work (a book's title, or else the text's opening) goes to
train or eval by a hash of --seed and its domain, so the splits share no work; give both runs the same seed:
    python -m memory.long_texts --split train --per-domain 150 --out data/datasets/memory_long/texts-train.jsonl
"""

import argparse
import bisect
import io
import itertools
import logging
import os
import random
import re
from collections import Counter
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import pyarrow.parquet as pq

from memory.domain_texts import (
    RowsClient,
    Source,
    bucket_text,
    chat_text,
    clean,
    cut_at_sentence,
    domain_texts,
    field_lines,
    is_english,
    is_eval_item,
    save_texts,
    wiki_article,
    with_header,
    word_count,
)

logger = logging.getLogger(__name__)

# Words in a text, per length bucket; a domain asks for as many texts of each bucket as its sources allow.
BUCKETS = {"1.5k-3k": (1500, 3000), "3k-8k": (3001, 8000), "8k-20k": (8001, 20000), "20k-40k": (20001, 40000)}
LONGEST = max(high for _, high in BUCKETS.values())
READ_BUDGET_BYTES = 3_000_000_000  # compressed parquet a source may read in one run
OPENING_WORDS = 100  # words of a text that name it when it has no work of its own
EXCERPT_FROM = 0.1  # share of a book's words skipped before an excerpt, past its front matter
GUTENBERG_END = re.compile(r"^.*\bEnd of (?:the )?Project Gutenberg.*$", re.IGNORECASE | re.MULTILINE)
FENCED_DIV = re.compile(r"^:::.*?^:::[ \t]*$", re.DOTALL | re.MULTILINE)
ATTRIBUTES = re.compile(r"\{[#.][^}\n]*\}|\{ref-type=\"[^\"\n]*\"\}")
LINK = re.compile(r"!?\[([^\]\n]*)\]\([^)\n]*\)")
CITATION = re.compile(r" ?\(?\[@[^\]\n]*\](?:[;,] ?\[@[^\]\n]*\])*\)?")
HEADING = re.compile(r"^#{1,6}[ \t]*", re.MULTILINE)
EMPHASIS = re.compile(r"\*\*|(?<![\w*\\])\*(?=\S)|(?<=\S)\*(?![\w*])")
SCRIPT_MARKS = re.compile(r"([\^~])([^\s^~]+)\1")  # pandoc's ^superscript^ and ~subscript~
ESCAPE = re.compile(r"\\([#.*&%$_])")
# Common Pile's PII scrub took pandoc citations ("[@ref]") for e-mail addresses and replaced each, with the period
# after it, by a mark.
REDACTED = re.compile(r"\s?\[?<(?:EMAIL_ADDRESS|IP_ADDRESS|PHONE_NUMBER)>")
REDACTED_SENTENCE_END = re.compile(rf"(?<![.!?]){REDACTED.pattern}(?=[A-Z])")
BACK_MATTER = re.compile(
    r"^(?:#+[ \t]*)?(?:[\dIVX]+\\?\.?[ \t]+)?(?:References|Bibliography|Acknowledge?ments?\.?|Supporting Information|"
    r"Supplementary Materials?|Additional [Ff]iles?\b.*|List of [Aa]bbreviations.*|Abbreviations|Figures and Tables|"
    r"Competing [Ii]nterests|Authors'? [Cc]ontributions|Conflicts? of [Ii]nterest)[ \t]*(?:\{[^}\n]*\})?[ \t]*$",
    re.MULTILINE,
)
PLAIN_WORD = re.compile(r"[(\"“]?[A-Za-z][A-Za-z'’-]*[.,;:)?!\"”]*")
GAO_CREDITS = re.compile(r"\s*In addition to the (?:individual|contact)s? named above,.*$", re.DOTALL)
MEETING_NOISE = re.compile(r"\{\w+\}")
SPEAKER_LABEL = re.compile(r"(?:^|(?<= ))([A-Z][\w'’ -]{0,40}?): ")
PATENT_NUMBER = re.compile(r"^\[\d+\] *", re.MULTILINE)


type RowGroup = tuple[dict, pq.FileMetaData, int]  # a parquet file, its metadata and a row group's index


@dataclass(frozen=True)
class LongSource(Source):
    """A Source read from its parquet files, `columns` only, `per_page` texts at most from one row group; rows of one
    `work` (by default the rendered text's opening) fall in one split."""

    columns: tuple[str, ...] = ("text",)
    work: Callable[[dict], str] | None = None


class RemoteFile(io.RawIOBase):
    """A file on the Hub as a seekable binary file whose every read is one HTTP range request through the client."""

    def __init__(self, client: RowsClient, url: str, size: int):
        super().__init__()
        self.client, self.url, self.size, self.position = client, url, size, 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        self.position = (0, self.position, self.size)[whence] + offset
        return self.position

    def readinto(self, buffer: memoryview) -> int:
        stop = min(self.size, self.position + len(buffer))
        if stop <= self.position:
            return 0
        data = self.client.byte_range(self.url, self.position, stop)
        buffer[: len(data)] = data
        self.position += len(data)
        return len(data)


def cut(text: str, max_words: int) -> str:
    """The first whole paragraphs of `text` that fit in max_words; a text whose first paragraph alone passes max_words
    is cut after its last sentence that fits instead, "" when none does."""
    paragraphs, kept, words = clean(text).split("\n\n"), [], 0
    for paragraph in paragraphs:
        words += word_count(paragraph)
        if words > max_words:
            break
        kept.append(paragraph)
    return "\n\n".join(kept) if kept else cut_at_sentence(paragraphs[0], max_words)


def unwrap(text: str) -> str:
    """Each paragraph of `text` on one line, its hard line breaks and runs of spaces made single spaces."""
    return "\n\n".join(" ".join(paragraph.split()) for paragraph in clean(text).split("\n\n"))


def line_paragraphs(text: str) -> str:
    """Each non-blank line of `text` a paragraph of its own, its runs of spaces made single spaces."""
    return "\n\n".join(" ".join(line.split()) for line in text.splitlines() if line.strip())


def is_prose(paragraph: str) -> bool:
    """Whether at least half of the paragraph's words are plain words, not numbers, markup or formulas."""
    words = paragraph.split()
    return sum(bool(PLAIN_WORD.fullmatch(word)) for word in words) >= len(words) / 2


def plain_markdown(text: str) -> str:
    """Pandoc markdown before its back matter (references, acknowledgments, supplements) as plain text: no figure or
    table blocks, attributes, citations, link targets, heading, emphasis or script marks, escapes or redaction marks; a
    redaction mark that took a sentence's end leaves a period."""
    back = BACK_MATTER.search(text)
    text = FENCED_DIV.sub("", text[: back.start()] if back else text)
    text = LINK.sub(r"\1", CITATION.sub("", ATTRIBUTES.sub("", text)))
    text = REDACTED.sub(" ", REDACTED_SENTENCE_END.sub(". ", text))
    return ESCAPE.sub(r"\1", SCRIPT_MARKS.sub(r"\2", EMPHASIS.sub("", HEADING.sub("", text))))


def work_name(title: str) -> str:
    """A title's letters and digits in lower case, so a book's names in two sources agree."""
    return re.sub(r"[^a-z0-9]+", "", title.lower())


def book_chapter(row: dict, max_words: int) -> str:
    book, _, part = row["book_id"].partition(".")
    header = field_lines({"Book": book, "Part": part.replace(".", ", ")})
    return with_header(header, unwrap(row["chapter"]), max_words, cut)


def booksum_title(row: dict) -> str:
    return work_name(row["book_id"].partition(".")[0])


def pg19_title(row: dict) -> str:
    return work_name(row["short_book_title"].rsplit(" by ", 1)[0])


def book_excerpt(row: dict, max_words: int) -> str:
    """An excerpt of a PG-19 book from the first paragraph past EXCERPT_FROM of its words, before the Gutenberg end
    notice, under the book's title and year."""
    end = GUTENBERG_END.search(row["text"])
    paragraphs = unwrap(row["text"][: end.start()] if end else row["text"]).split("\n\n")
    totals = list(itertools.accumulate(map(word_count, paragraphs)))
    start = bisect.bisect_right(totals, EXCERPT_FROM * totals[-1])
    header = field_lines({"Book": row["short_book_title"], "Published": row["publication_date"]})
    return with_header(header, "\n\n".join(paragraphs[start:]), max_words, cut)


def arxiv_paper(row: dict, max_words: int) -> str:
    paragraphs = unwrap(plain_markdown(row["text"])).split("\n\n")
    return cut("\n\n".join(paragraph for paragraph in paragraphs if is_prose(paragraph)), max_words)


def pubmed_article(row: dict, max_words: int) -> str:
    paragraphs = line_paragraphs(plain_markdown(row["text"])).split("\n\n")
    return cut("\n\n".join(paragraph for paragraph in paragraphs if is_prose(paragraph)), max_words)


def gao_report(row: dict, max_words: int) -> str:
    return cut(GAO_CREDITS.sub("", row["report"]), max_words)


def annual_report(row: dict, max_words: int) -> str:
    paragraphs = line_paragraphs(re.sub(r"~+", "", row["text"])).split("\n\n")
    return cut("\n\n".join(paragraph for paragraph in paragraphs if is_prose(paragraph)), max_words)


def meeting_turns(row: dict, max_words: int) -> str:
    """A QMSum meeting's speaker turns as paragraphs: a speaker is a label before ": " that leads three turns or more,
    and a turn left without words once its noise marks ({vocalsound}, {disfmarker}, ...) go is dropped."""
    text = " ".join(row["input"].split())
    speakers = [label for label, count in Counter(SPEAKER_LABEL.findall(text)).items() if count >= 3]
    if not speakers:
        return ""
    labels = "|".join(re.escape(speaker) for speaker in sorted(speakers, key=len, reverse=True))
    turns = [
        re.sub(r" (?=[.,?!])", "", " ".join(MEETING_NOISE.sub("", turn).split()))
        for turn in re.split(rf" (?=(?:{labels}): )", text)
    ]
    return cut("\n\n".join(turn for turn in turns if not re.fullmatch(rf"(?:{labels}):[^A-Za-z]*", turn)), max_words)


def line_text(row: dict, max_words: int) -> str:
    return cut(line_paragraphs(row["text"]), max_words)


def python_file(row: dict, max_words: int) -> str:
    if row["autogenerated"] or row["alpha_frac"] < 0.5:
        return ""
    header = f"The file {row['path']} of the {row['repo_name']} repository:"
    code = cut(row["content"], max_words - word_count(header) - 2)
    return f"{header}\n\n```python\n{code}\n```" if code else ""


def court_opinion(row: dict, max_words: int) -> str:
    return cut("\n".join(line.strip() for line in row["text"].splitlines()), max_words)


def wildchat_conversation(row: dict, max_words: int) -> str:
    """A WildChat conversation of two user turns or more, each message in English, not flagged toxic."""
    if row["toxic"] or row["turn"] < 2 or any(message["language"] != "English" for message in row["conversation"]):
        return ""
    return chat_text(row["conversation"], max_words)


def patent_description(row: dict, max_words: int) -> str:
    return cut(PATENT_NUMBER.sub("", line_paragraphs(row["description"])), max_words)


def spoken_text(row: dict, max_words: int) -> str:
    return cut(row["text"], max_words) if is_english(row["text"][:2000]) else ""


DOMAINS: dict[str, tuple[LongSource, ...]] = {
    "books": (
        LongSource(
            "kmfoda/booksum",
            "default",
            "train",
            book_chapter,
            per_page=30,
            columns=("book_id", "chapter"),
            work=booksum_title,
        ),
        LongSource(
            "emozilla/pg19",
            "default",
            "train",
            book_excerpt,
            per_page=100,
            columns=("short_book_title", "publication_date", "text"),
            work=pg19_title,
        ),
    ),
    "science": (LongSource("common-pile/arxiv_papers_filtered", "default", "train", arxiv_paper),),
    "biomedicine": (LongSource("common-pile/pubmed_filtered", "default", "train", pubmed_article, per_page=20),),
    "government": (
        LongSource("ccdv/govreport-summarization", "document", "train", gao_report, per_page=25, columns=("report",)),
    ),
    "finance": (LongSource("PleIAs/SEC", "default", "train", annual_report, per_page=25),),
    "encyclopedia": (
        LongSource(
            "wikimedia/wikipedia",
            "20231101.en",
            "train",
            partial(wiki_article, cut=cut),
            per_page=25,
            columns=("title", "text"),
        ),
    ),
    "meetings": (
        LongSource("pszemraj/qmsum-cleaned", "no-prefix", "train", meeting_turns, per_page=100, columns=("input",)),
        LongSource("common-pile/uk_hansard_filtered", "default", "train", line_text),
    ),
    "code": (
        LongSource(
            "codeparrot/codeparrot-clean",
            "default",
            "train",
            python_file,
            per_page=20,
            columns=("repo_name", "path", "content", "autogenerated", "alpha_frac"),
        ),
    ),
    "legal": (
        LongSource("common-pile/caselaw_access_project_filtered", "default", "train", court_opinion, per_page=30),
    ),
    "chat": (
        LongSource(
            "allenai/WildChat-1M",
            "default",
            "train",
            wildchat_conversation,
            columns=("conversation", "toxic", "turn"),
        ),
        LongSource("common-pile/ubuntu_irc_filtered", "default", "train", line_text, per_page=20),
    ),
    "patents": (
        LongSource(
            "NortheasternUniversity/big_patent",
            "all",
            "train",
            patent_description,
            per_page=25,
            columns=("description",),
        ),
    ),
    "speech": (LongSource("common-pile/youtube_filtered", "default", "train", spoken_text, per_page=20),),
}


def opening(text: str) -> str:
    return " ".join(text.split()[:OPENING_WORDS])


def row_groups(client: RowsClient, source: LongSource, rng: random.Random) -> Iterator[RowGroup]:
    """(file, its parquet metadata, row group index) for the source's row groups: its files in a seeded random order,
    each file's row groups shuffled; a file's metadata is read when its turn comes."""
    files = client.parquet_files(source)
    for file in rng.sample(files, len(files)):
        metadata = pq.read_metadata(RemoteFile(client, file["url"], file["size"]))
        for index in rng.sample(range(metadata.num_row_groups), metadata.num_row_groups):
            yield file, metadata, index


def read_rows(client: RowsClient, columns: tuple[str, ...], group: RowGroup) -> list[dict]:
    """The row group's rows as {column: value}, without a row that lacks a value."""
    file, metadata, index = group
    parquet = pq.ParquetFile(RemoteFile(client, file["url"], file["size"]), metadata=metadata)
    rows = parquet.read_row_group(index, columns=list(columns)).to_pylist()
    return [row for row in rows if None not in row.values()]


def group_bytes(group: RowGroup, columns: tuple[str, ...]) -> int:
    """Compressed bytes of the row group's chunks of `columns` (a nested column by its top name)."""
    _, metadata, index = group
    chunks = metadata.row_group(index)
    return sum(
        chunks.column(position).total_compressed_size
        for position in range(chunks.num_columns)
        if chunks.column(position).path_in_schema.split(".")[0] in columns
    )


def is_split_row(source: LongSource, domain: str, row: dict, text: str, args: argparse.Namespace) -> bool:
    """Whether the row's work goes to args.split, its work hashed under its domain so that sources agree."""
    work = source.work(row) if source.work else opening(text)
    return is_eval_item(domain, work, args.seed) == (args.split == "eval")


def source_texts(
    client: RowsClient,
    pool: ThreadPoolExecutor,
    domain: str,
    source: LongSource,
    target: int,
    need: Counter,
    *,
    openings: set[str],
    args: argparse.Namespace,
) -> Iterator[tuple[str, str]]:
    """Up to `target` (bucket, text) pairs from row groups of the source, read args.workers at a time until
    READ_BUDGET_BYTES, from rows of the split whose text's opening is not in `openings`, each text in the bucket
    `bucket_text` picks and at most source.per_page from a row group. A text taken counts against `need`."""
    rng = random.Random(f"{args.split}-{args.seed}-{source.key}")
    groups, found, budget = row_groups(client, source, rng), 0, READ_BUDGET_BYTES
    while budget > 0 and (batch := list(itertools.islice(groups, args.workers))):
        for group, rows in zip(batch, pool.map(partial(read_rows, client, source.columns), batch), strict=True):
            budget -= group_bytes(group, source.columns)
            taken = 0
            for row in rng.sample(rows, len(rows)):
                whole = source.render(row, LONGEST)
                if not whole or opening(whole) in openings or not is_split_row(source, domain, row, whole, args):
                    continue
                picked = bucket_text(source.render, row, need, rng, set(), BUCKETS)
                if picked is None:
                    continue
                need[picked[0]] -= 1
                openings.add(opening(whole))
                yield picked
                found, taken = found + 1, taken + 1
                if found == target:
                    return
                if taken == source.per_page:
                    break
    logger.info(f"{source.key}: read budget spent or row groups exhausted")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=("train", "eval"), required=True)
    parser.add_argument("--per-domain", type=int, required=True)
    parser.add_argument("--domains", nargs="+", choices=tuple(DOMAINS), default=tuple(DOMAINS))
    parser.add_argument("--seed", type=int, default=0, help="the same for the train and the eval run")
    parser.add_argument("--workers", type=int, default=2, help="row groups read at once")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    client, openings = RowsClient(os.environ.get("HF_TOKEN")), set()
    with ThreadPoolExecutor(args.workers) as pool:
        records = [
            record
            for domain in args.domains
            for record in domain_texts(
                domain,
                DOMAINS[domain],
                args.per_domain,
                BUCKETS,
                partial(source_texts, client, pool, domain, openings=openings, args=args),
            )
        ]
    save_texts(records, BUCKETS, args)


if __name__ == "__main__":
    main()
