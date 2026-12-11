"""Texts for memory.self_study from many domains and of very different lengths, read as JSON rows of public Hugging
Face datasets through the datasets-server API (stdlib only; HF_TOKEN is sent when set). Each source's pages of 100 rows
are dealt to train or eval by a hash of --seed, so the two splits never share a row; give both runs the same seed. One
JSON line per text, {"text", "form", "source", "words"}, in seeded random order:
    python -m memory.domain_texts --split train --per-domain 800 --out data/datasets/memory_domains/texts-train.jsonl
"""

import argparse
import hashlib
import html
import http.client
import json
import logging
import math
import os
import random
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path

logger = logging.getLogger(__name__)

API = "https://datasets-server.huggingface.co"
PAGE_ROWS = 100  # the most rows the API returns at once
EVAL_ONE_IN = 10  # one page in this many goes to eval
REQUEST_INTERVAL_SECONDS = 2.0  # the API's CDN answers 429 for minutes after a burst
RETRIES = 8
BACKOFF_SECONDS = 15.0
TIMEOUT_SECONDS = 120
PAGE_BUDGET = 20  # pages a source may read per text it is asked for, over its per-page cap
# Words in a text, per length bucket; a domain asks for as many texts of each bucket as its sources allow.
BUCKETS = {"short": (20, 80), "medium": (81, 300), "long": (301, 600), "very_long": (601, 1000)}
LONGEST = max(high for _, high in BUCKETS.values())
SPEAKERS = {"user": "User", "assistant": "Assistant"}
ENGLISH_WORDS = frozenset(
    {"the", "and", "of", "to", "in", "is", "that", "it", "for", "you", "with", "on", "are", "was"}
)
SENTENCE_END = re.compile(r"[.!?][\"'”’)\]]*(?=\s|$)")
WIKI_STOP = re.compile(
    r"^(?:See also|References|External links|Notes|Further reading|Bibliography|Sources|Footnotes|Citations|"
    r"Discography|Track listing|Personnel|Charts|Filmography|Selected works|Works|Awards|Gallery)\s*$",
    re.MULTILINE,
)
MUSIC_TITLE = re.compile(r"\((?:[\w .'-]+ )?(?:album|song|single|EP|band|musician|singer|rapper|composer|opera)\)$")
MUSIC_LEAD = re.compile(
    r"\b(?:is|was|are|were) (?:an?|the) [^.]{0,80}?\b(?:album|EP|single|song|band|singer|songwriter|rapper|musician|"
    r"composer|guitarist|pianist|drummer|bassist|violinist|cellist|saxophonist|trumpeter|conductor|orchestra|opera|"
    r"musical instrument|record producer|choir|girl group|boy group|soundtrack|music festival|record label)s?(?![\w-])"
)
PHYSICS = ("astro-ph", "cond-mat", "gr-qc", "hep-", "math-ph", "nlin", "nucl-", "physics", "quant-ph")
CHATML_TURN = re.compile(r"<\|im_start\|>(user|assistant)\n(.*?)<\|im_end\|>", re.DOTALL)
REUTERS_HEADER = re.compile(r"^.{0,300}?\d+ Min Read\s+", re.DOTALL)
REUTERS_PHOTO = re.compile(r"(?:FILE PHOTO: )?[^.\n]*\b\d{4}\. REUTERS/[^\s/]+(?: [A-Z][\w'-]*)?(?:/File Photo)?\s*")
NEWS_CREDITS = re.compile(r"\s*\b(?:Reporting|Additional reporting|Editing|Writing|Compiled) [Bb]y\b.*", re.DOTALL)


@dataclass(frozen=True)
class Source:
    """A dataset split read page by page: `group`, when set, merges a page's rows into the rows to render, and
    `render` turns a row and a word budget into a text of at most that many words ("" for none)."""

    dataset: str
    config: str
    split: str
    render: Callable[[dict, int], str]
    group: Callable[[list[dict]], list[dict]] | None = None
    per_page: int = 10  # texts kept from one page at most, so a domain spreads over its source

    @property
    def key(self) -> str:
        return f"{self.dataset}/{self.config}/{self.split}"


def clean(text: str) -> str:
    """Unix line ends, no trailing spaces on a line, at most one blank line in a row, no outer whitespace."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def word_count(text: str) -> int:
    return len(text.split())


def bucket_of(words: int, buckets: dict[str, tuple[int, int]] = BUCKETS) -> str | None:
    return next((name for name, (low, high) in buckets.items() if low <= words <= high), None)


def even_split(total: int, parts: int) -> list[int]:
    """`total` dealt into `parts` counts that differ by at most one, the larger first."""
    return [total // parts + (index < total % parts) for index in range(parts)]


def cut_at_sentence(text: str, max_words: int) -> str:
    """The longest start of `text` that ends a sentence and has at most max_words words; "" when none does."""
    best = ""
    for end in SENTENCE_END.finditer(text):
        head = text[: end.end()]
        if word_count(head) > max_words:
            break
        best = head
    return best.strip()


def fit(text: str, max_words: int) -> str:
    """The first paragraphs of `text` that fit in max_words, then the sentences of the next one that still fit."""
    kept, words = [], 0
    for paragraph in clean(text).split("\n\n"):
        size = word_count(paragraph)
        if words + size > max_words:
            kept.append(cut_at_sentence(paragraph, max_words - words))
            break
        kept.append(paragraph)
        words += size
    return "\n\n".join(part for part in kept if part)


def with_header(header: str, body: str, max_words: int, cut: Callable[[str, int], str] = fit) -> str:
    """The header, then as much of the body as `cut` keeps in what is left of max_words; "" when no body fits."""
    body = cut(body, max_words - word_count(header))
    return f"{header}\n\n{body}" if body else ""


def field_lines(fields: dict[str, object]) -> str:
    """One "Name: value" line per field whose value is known."""
    known = {name: str(value).strip() for name, value in fields.items() if value is not None}
    return "\n".join(f"{name}: {value}" for name, value in known.items() if value and value.lower() != "unknown")


def transcript(messages: list[dict], max_words: int) -> str:
    """The conversation's turns as paragraphs led by their speaker, as many of the first as fit in max_words."""
    turns, words = [], 0
    for message in messages:
        turn = f"{SPEAKERS[message['role']]}: {message['content'].strip()}"
        if words + word_count(turn) > max_words:
            break
        turns.append(turn)
        words += word_count(turn)
    return "\n\n".join(turns)


def chat_text(messages: list[dict], max_words: int) -> str:
    """The transcript of a conversation's user and assistant turns, or "" when it keeps no reply."""
    text = transcript([message for message in messages if message["role"] in SPEAKERS], max_words)
    return text if "\n\nAssistant: " in text else ""


def is_english(text: str) -> bool:
    words = re.findall(r"[a-z]+", text.lower())
    return bool(words) and sum(word in ENGLISH_WORDS for word in words) / len(words) >= 0.08


def unwrap_command(text: str, command: str) -> str:
    """`text` with each `\\command{...}` replaced by its braced argument, nested braces matched."""
    opening = "\\" + command + "{"
    while (start := text.find(opening)) != -1:
        depth, end = 1, start + len(opening)
        while end < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[end], 0)
            end += 1
        text = text[:start] + text[start + len(opening) : end - 1] + text[end:]
    return text


def is_eval_item(key: str, item: int | str, seed: int) -> bool:
    """Whether an item of `key` (a page number, or the name of a work) goes to eval: one in EVAL_ONE_IN, by a hash."""
    digest = hashlib.sha256(f"{seed}/{key}/{item}".encode()).hexdigest()
    return int(digest, 16) % EVAL_ONE_IN == 0


def split_pages(key: str, num_rows: int, split: str, seed: int) -> list[int]:
    """The pages of a source's rows that belong to the split, in order: a page is eval or train by its seeded hash."""
    return [
        page for page in range(math.ceil(num_rows / PAGE_ROWS)) if is_eval_item(key, page, seed) == (split == "eval")
    ]


def bucket_text(
    render: Callable[[dict, int], str],
    row: dict,
    need: Counter,
    rng: random.Random,
    seen: set[str],
    buckets: dict[str, tuple[int, int]] = BUCKETS,
) -> tuple[str, str] | None:
    """The row rendered for the bucket that most needs texts among those it can fill, as (bucket, text): rendered at
    a bucket's most words, it must keep at least the bucket's fewest and not be in `seen`. None when it fills none."""
    for name in sorted(buckets, key=lambda name: (-need[name], rng.random())):
        text = render(row, buckets[name][1])
        if bucket_of(word_count(text), buckets) == name and text not in seen:
            return name, text
    return None


def oasst_chat(row: dict, max_words: int) -> str:
    messages = [{"role": role, "content": content} for role, content in CHATML_TURN.findall(row["text"])]
    text = chat_text(messages, max_words)
    return text if is_english(text) else ""


def no_robots_chat(row: dict, max_words: int) -> str:
    return chat_text(row["messages"], max_words) if row["category"] == "Chat" else ""


def no_robots_task(row: dict, max_words: int) -> str:
    if row["category"] == "Chat":
        return ""
    turns = {message["role"]: message["content"].strip() for message in reversed(row["messages"])}
    return clean(f"Instruction: {turns['user']}\n\nResponse: {turns['assistant']}")


def dolly_task(row: dict, max_words: int) -> str:
    context = f"\n\nContext: {row['context'].strip()}" if row["context"].strip() else ""
    return clean(f"Instruction: {row['instruction'].strip()}{context}\n\nResponse: {row['response'].strip()}")


def gsm8k_math(row: dict, max_words: int) -> str:
    solution, _, answer = re.sub(r"<<[^>]*>>", "", row["answer"]).partition("####")
    return clean(f"Problem: {row['question']}\n\nSolution: {solution.strip()}\n\nAnswer: {answer.strip()}")


def competition_math(row: dict, max_words: int) -> str:
    solution = unwrap_command(re.sub(r"\[asy\].*?\[/asy\]", "", row["solution"], flags=re.DOTALL), "boxed")
    problem = re.sub(r"\[asy\].*?\[/asy\]", "", row["problem"], flags=re.DOTALL)
    return clean(f"Problem ({row['type']}, {row['level']}): {problem.strip()}\n\nSolution: {solution.strip()}")


def pubmed_abstract(row: dict, max_words: int) -> str:
    title = row["title"].strip()
    title = title[1:-2] + "." if title.startswith("[") and title.endswith("].") else title
    return with_header(title, row["content"], max_words)


def magicoder_code(row: dict, max_words: int) -> str:
    return clean(f"{row['problem'].strip()}\n\n{row['solution'].strip()}")


def code_search_net(row: dict, max_words: int) -> str:
    if not row["func_documentation_string"].strip():
        return ""
    language = row["language"]
    header = (
        f"A {language} function `{row['func_name']}` from the {row['repository_name']} repository, file "
        f"{row['func_path_in_repository']}:"
    )
    return f"{header}\n\n```{language}\n{clean(row['whole_func_string'])}\n```"


def wiki_article(row: dict, max_words: int, cut: Callable[[str, int], str] = fit) -> str:
    """A Wikipedia article's title and its text before its first list section, cut to max_words by `cut`; "" for a
    list or a disambiguation page."""
    title, text = row["title"], row["text"]
    if title.startswith("List of") or "may refer to" in text[:300]:
        return ""
    stop = WIKI_STOP.search(text)
    paragraphs = cut(text[: stop.start()] if stop else text, max_words - word_count(title)).split("\n\n")
    while paragraphs and not SENTENCE_END.search(paragraphs[-1][-3:]):
        paragraphs.pop()  # a heading with no section text after it
    return f"{title}\n\n" + "\n\n".join(paragraphs) if paragraphs else ""


def is_music_article(row: dict) -> bool:
    return bool(MUSIC_TITLE.search(row["title"]) or MUSIC_LEAD.search(row["text"][:300].split(". ")[0]))


def wiki_music(row: dict, max_words: int) -> str:
    return wiki_article(row, max_words) if is_music_article(row) else ""


def wiki_general(row: dict, max_words: int) -> str:
    return "" if is_music_article(row) else wiki_article(row, max_words)


def pitchfork_review(row: dict, max_words: int) -> str:
    header = field_lines(
        {
            "Album": row["album"],
            "Artist": row["artist"],
            "Genre": row["genre"],
            "Pitchfork score": row["score"],
            "Reviewer": row["author"],
        }
    )
    return with_header(header, row["review"], max_words)


def movie_plot(row: dict, max_words: int) -> str:
    header = field_lines(
        {
            "Film": row["Title"],
            "Released": row["Release Year"],
            "Origin": row["Origin/Ethnicity"],
            "Genre": row["Genre"],
            "Director": row["Director"],
            "Cast": row["Cast"],
        }
    )
    return with_header(header, row["Plot"], max_words)


def cmu_book(row: dict, max_words: int) -> str:
    header = field_lines({"Book": row["title"], "Author": row["author"], "Published": row["pub_year"]})
    return with_header(header, html.unescape(row["summary"]).lstrip(" :"), max_words)


def booksum_chapter(row: dict, max_words: int) -> str:
    book, _, part = row["book_id"].partition(".")
    header = field_lines({"Book": book, "Part": part.replace(".", ", ")})
    return with_header(f"{header}\nSummary:", row["summary_text"], max_words)


def arxiv_physics(row: dict, max_words: int) -> str:
    categories = row["categories"] if isinstance(row["categories"], list) else row["categories"].split()
    if not categories or not categories[0].startswith(PHYSICS):
        return ""
    title, abstract = (" ".join(row[field].split()) for field in ("title", "abstract"))
    return with_header(title, abstract, max_words)


def xsum_news(row: dict, max_words: int) -> str:
    return fit(f"{row['summary']}\n{row['document']}".replace("\n", "\n\n"), max_words)


def cnn_news(row: dict, max_words: int) -> str:
    article = row["article"]
    return fit(article, max_words) if re.match(r"(?:[A-Z][\w ,.'-]{0,60})?\(CNN\)", article) else ""


def financial_news(row: dict, max_words: int) -> str:
    body = NEWS_CREDITS.sub("", REUTERS_PHOTO.sub("", REUTERS_HEADER.sub("", row["text"])))
    return with_header(row["title"].strip(), body, max_words)


def ten_k_filings(rows: list[dict]) -> list[dict]:
    """Consecutive rows of one filing merged into {"ticker", "filing", "passages"} of at most LONGEST words, each
    distinct passage once."""
    merged = []
    for row in rows:
        passage = " ".join(row["context"].split())
        last = merged[-1] if merged else None
        same = last is not None and (last["ticker"], last["filing"]) == (row["ticker"], row["filing"])
        if same and passage in last["passages"]:
            continue
        if same and word_count(" ".join(last["passages"])) + word_count(passage) <= LONGEST:
            last["passages"].append(passage)
        else:
            merged.append({"ticker": row["ticker"], "filing": row["filing"], "passages": [passage]})
    return merged


def ten_k_passages(row: dict, max_words: int) -> str:
    header = f"Passages from the {row['filing'].split('_')[0]} Form 10-K annual report of {row['ticker']}:"
    return with_header(header, "\n\n".join(row["passages"]), max_words)


def sciq_science(row: dict, max_words: int) -> str:
    support = row["support"].strip()
    question = f"Question: {row['question'].strip()}\nAnswer: {row['correct_answer'].strip()}"
    return clean(f"{support}\n\n{question}") if support else ""


def wikihow_steps(row: dict, max_words: int) -> str:
    """A wikiHow article's title and step paragraphs, each led by its numbered step when the steps and paragraphs pair
    up; the source glues sentences without a space and paragraphs with a comma."""
    title = re.sub(r"\d+$", "", row["title"].strip())
    steps = [step.strip().rstrip(",") for step in row["headline"].strip().split(",\n")]
    text = re.sub(r"(?<=[a-z][.!?])(?=[A-Z])", " ", row["text"].strip())
    paragraphs = [clean(part).rstrip(";") for part in re.split(r";?\s*\n\s*,\s*|(?<=[.!?]),\s+(?=[A-Z])", text)]
    if len(steps) == len(paragraphs):
        paragraphs = [
            f"{index}. {step}\n{body}" for index, (step, body) in enumerate(zip(steps, paragraphs, strict=True), 1)
        ]
    return with_header(title, "\n\n".join(paragraphs), max_words)


def recipe(row: dict, max_words: int) -> str:
    return clean(row["input"])


def billsum_summary(row: dict, max_words: int) -> str:
    summary = re.sub(r"^\. The expanded summary .*? is repeated here\.\)\s*", "", " ".join(row["summary"].split()))
    return with_header(row["title"].strip(), summary, max_words)


def ecthr_facts(row: dict, max_words: int) -> str:
    facts = "\n\n".join(re.sub(r"^\d+\.\s+", "", fact.strip()) for fact in row["text"])
    return with_header("The facts of a case before the European Court of Human Rights:", facts, max_words)


DOMAINS: dict[str, tuple[Source, ...]] = {
    "chat": (
        Source("OpenAssistant/oasst_top1_2023-08-25", "default", "train", oasst_chat),
        Source("HuggingFaceH4/no_robots", "default", "train", no_robots_chat),
    ),
    "task": (
        Source("databricks/databricks-dolly-15k", "default", "train", dolly_task),
        Source("HuggingFaceH4/no_robots", "default", "train", no_robots_task),
    ),
    "math": (
        Source("openai/gsm8k", "main", "train", gsm8k_math),
        Source("qwedsacf/competition_math", "default", "train", competition_math),
    ),
    "biomedicine": (Source("MedRAG/pubmed", "default", "train", pubmed_abstract),),
    "code": (
        Source("ise-uiuc/Magicoder-OSS-Instruct-75K", "default", "train", magicoder_code),
        Source("code-search-net/code_search_net", "all", "train", code_search_net, per_page=4),
    ),
    "music": (
        Source("wikimedia/wikipedia", "20231101.en", "train", wiki_music),
        Source("statworx/pitchfork_album_reviews", "default", "train", pitchfork_review),
    ),
    "movies": (Source("vishnupriyavr/wiki-movie-plots-with-summaries", "default", "train", movie_plot),),
    "books": (
        Source("textminr/cmu-book-summaries", "default", "train", cmu_book),
        Source("kmfoda/booksum", "default", "train", booksum_chapter, per_page=4),
    ),
    "physics": (Source("gfissore/arxiv-abstracts-2021", "default", "train", arxiv_physics),),
    "news": (
        Source("EdinburghNLP/xsum", "default", "train", xsum_news),
        Source("abisee/cnn_dailymail", "3.0.0", "train", cnn_news),
    ),
    "finance": (
        Source("ashraq/financial-news-articles", "default", "train", financial_news),
        Source("virattt/financial-qa-10K", "default", "train", ten_k_passages, group=ten_k_filings),
    ),
    "science": (Source("allenai/sciq", "default", "train", sciq_science),),
    "encyclopedia": (Source("wikimedia/wikipedia", "20231101.en", "train", wiki_general),),
    "howto": (
        Source("Lajvi/wikihowAll", "default", "train", wikihow_steps, per_page=4),
        Source("corbt/all-recipes", "default", "train", recipe),
    ),
    "legal": (
        Source("FiscalNote/billsum", "default", "train", billsum_summary),
        Source("coastalcph/lex_glue", "ecthr_a", "train", ecthr_facts),
    ),
}


class RowsClient:
    """The datasets-server API and byte ranges of the parquet files it lists, one request per
    REQUEST_INTERVAL_SECONDS across threads; a 429, 5xx or dropped connection holds every thread back for a backoff
    that doubles per retry."""

    def __init__(self, token: str | None):
        self.headers = {"Authorization": f"Bearer {token}"} if token else {}
        self.lock = threading.Lock()
        self.next_request = 0.0

    def num_rows(self, source: Source) -> int:
        sizes = self._get("size", dataset=source.dataset)["size"]["splits"]
        return next(
            size["num_rows"] for size in sizes if (size["config"], size["split"]) == (source.config, source.split)
        )

    def page(self, source: Source, page: int) -> list[dict]:
        """The page's rows, without a row the API truncated."""
        rows = self._get(
            "rows",
            dataset=source.dataset,
            config=source.config,
            split=source.split,
            offset=page * PAGE_ROWS,
            length=PAGE_ROWS,
        )["rows"]
        return [row["row"] for row in rows if not row["truncated_cells"]]

    def parquet_files(self, source: Source) -> list[dict]:
        """The source's parquet files, each {"url", "size", ...}, in the order the API lists them."""
        files = self._get("parquet", dataset=source.dataset, config=source.config)["parquet_files"]
        return [file for file in files if file["split"] == source.split]

    def byte_range(self, url: str, start: int, stop: int) -> bytes:
        """Bytes [start, stop) of the public file at `url`; the token stays with the API, off the file's redirects."""
        return self._fetch(url, {"Range": f"bytes={start}-{stop - 1}"}, bytes)

    def _get(self, path: str, **params: object) -> dict:
        return self._fetch(f"{API}/{path}?{urllib.parse.urlencode(params)}", self.headers, json.loads)

    def _fetch[T](self, url: str, headers: dict[str, str], parse: Callable[[bytes], T]) -> T:
        for attempt in range(RETRIES):
            self._wait_turn()
            try:
                request = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as reply:
                    if "Range" in headers and reply.status != 206:
                        raise RuntimeError(f"{url} answered a range request with HTTP {reply.status}, not 206")
                    return parse(reply.read())
            except urllib.error.HTTPError as error:
                if error.code != 429 and error.code < 500:
                    raise
                failure = f"HTTP {error.code}"
            except (OSError, http.client.HTTPException, json.JSONDecodeError) as error:
                failure = repr(error)
            delay = BACKOFF_SECONDS * 2**attempt
            logger.warning(f"{url} {headers.get('Range', '')}: {failure}, retrying in {delay:.0f} s")
            with self.lock:
                self.next_request = max(self.next_request, time.monotonic() + delay)
        raise RuntimeError(f"{url} still fails after {RETRIES} tries; the Hugging Face servers may be down")

    def _wait_turn(self) -> None:
        with self.lock:
            now = time.monotonic()
            start = max(now, self.next_request)
            self.next_request = start + REQUEST_INTERVAL_SECONDS
        time.sleep(start - now)


def source_texts(
    client: RowsClient,
    pool: ThreadPoolExecutor,
    source: Source,
    target: int,
    need: Counter,
    seen: set[str],
    args: argparse.Namespace,
) -> Iterator[tuple[str, str]]:
    """Up to `target` (bucket, text) pairs from random pages of the source that belong to the split, each text in the
    bucket `bucket_text` picks, at most source.per_page from a page and at most PAGE_BUDGET pages read per text asked.
    A text taken counts against `need` and joins `seen`."""
    rng = random.Random(f"{args.split}-{args.seed}-{source.key}")
    pages = split_pages(source.key, client.num_rows(source), args.split, args.seed)
    rng.shuffle(pages)
    pages = pages[: PAGE_BUDGET * math.ceil(target / source.per_page)]
    found = 0
    for start in range(0, len(pages), args.workers):
        for rows in pool.map(lambda page: client.page(source, page), pages[start : start + args.workers]):
            rows = source.group(rows) if source.group else rows
            taken = 0
            for row in rng.sample(rows, len(rows)):
                picked = bucket_text(source.render, row, need, rng, seen)
                if picked is None:
                    continue
                need[picked[0]] -= 1
                seen.add(picked[1])
                yield picked
                found, taken = found + 1, taken + 1
                if found == target:
                    return
                if taken == source.per_page:
                    break


def domain_texts(
    domain: str,
    sources: Sequence[Source],
    per_domain: int,
    buckets: dict[str, tuple[int, int]],
    texts: Callable[[Source, int, Counter], Iterator[tuple[str, str]]],
) -> list[dict]:
    """per_domain texts of the domain, spread evenly over `buckets` as far as its sources allow and shared evenly
    between its sources; a source that runs short leaves its rest to the sources after it. `texts(source, target,
    need)` yields up to `target` (bucket, text) pairs from the source and counts each against `need`."""
    records = []
    need = Counter(dict(zip(buckets, even_split(per_domain, len(buckets)), strict=True)))
    for index, source in enumerate(sources):
        target = math.ceil((per_domain - len(records)) / (len(sources) - index))
        taken = Counter()
        for bucket, text in texts(source, target, need):
            records.append({"text": text, "form": domain, "source": source.dataset, "words": word_count(text)})
            taken[bucket] += 1
        logger.info(f"{domain}: {taken.total()} of {target} texts from {source.key}, {dict(taken)}")
    if len(records) < per_domain:
        logger.warning(f"{domain}: only {len(records)} of {per_domain} texts")
    return records


def save_texts(records: list[dict], buckets: dict[str, tuple[int, int]], args: argparse.Namespace) -> None:
    """The records to args.out as JSON lines in an order seeded by the split and seed, and their count per bucket."""
    random.Random(f"{args.split}-{args.seed}").shuffle(records)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(record) + "\n" for record in records))
    counts = Counter((record["form"], bucket_of(record["words"], buckets)) for record in records)
    for domain in args.domains:
        logger.info(f"{domain}: {', '.join(f'{name} {counts[domain, name]}' for name in buckets)}")
    logger.info(f"{len(records)} texts in {args.out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=("train", "eval"), required=True)
    parser.add_argument("--per-domain", type=int, required=True)
    parser.add_argument("--domains", nargs="+", choices=tuple(DOMAINS), default=tuple(DOMAINS))
    parser.add_argument("--seed", type=int, default=0, help="the same for the train and the eval run")
    parser.add_argument("--workers", type=int, default=2, help="API requests in flight at once")
    parser.add_argument("--exclude", type=Path, nargs="*", default=(), help="jsonl files whose texts are skipped")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    seen = {json.loads(line)["text"] for path in args.exclude for line in path.read_text().splitlines()}
    client = RowsClient(os.environ.get("HF_TOKEN"))
    with ThreadPoolExecutor(args.workers) as pool:
        texts = partial(source_texts, client, pool, seen=seen, args=args)
        records = [
            record
            for domain in args.domains
            for record in domain_texts(domain, DOMAINS[domain], args.per_domain, BUCKETS, texts)
        ]
    save_texts(records, BUCKETS, args)


if __name__ == "__main__":
    main()
