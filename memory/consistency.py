"""Keeps the questions of text episodes (memory.text_facts) that a reader of the text answers, so that the memory is
trained and scored only on questions the text settles. Each answerable question goes, with the other questions of its
piece (memory.long_episodes.piece_spans), to Inkling-2-Mini reading that piece, and stays when a reply, of READS at
most, gives its answer (settles). Each unanswerable question goes, with the others of its episode, to a model reading
the whole text, and stays when that model says the text does not answer it: a question written for one window of a
long text may be answered in another. An episode left with no answerable question is dropped. One JSON line per kept
episode:
    python -m memory.consistency data/datasets/memory_long/facts-train-minimax.jsonl \\
        --out data/datasets/memory_long/facts-train-checked.jsonl
"""

import argparse
import dataclasses
import json
import logging
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from memory.hosted import BACKENDS, Client
from memory.long_episodes import piece_spans
from memory.profiles import parse_json
from memory.scoring import settles

logger = logging.getLogger(__name__)

ABSENT = "absent_attribute"
READS = 2
FIND_TOKENS = 1500  # OpenAI counts a call's token limit against the per-minute limit, and a reply takes about 50
EFFORT_TOKENS = {"low": FIND_TOKENS, "medium": 6000, "high": 16000}  # room for the finder's reasoning
READ = """Read the text below, then answer each numbered question with the exact words of the text that answer it, as \
few as answer it whole. If the text does not answer a question, write unknown. Reply with one line per question, \
"<number>. <answer>", and nothing else.

Text:
{text}

Questions:
{questions}"""
FIND = """Read the text below, then say which of the numbered questions it answers, even in part or in other words. \
Answer with a JSON object {{"answered": [<numbers>]}} and nothing else.

Text:
{text}

Questions:
{questions}"""
NUMBERED = re.compile(r"^\s*(\d+)[.)]\s*(.*)$")


def numbered(questions: list[str]) -> str:
    return "\n".join(f"{index}. {question}" for index, question in enumerate(questions, 1))


def parse_numbered(reply: str | None, count: int) -> list[str | None]:
    """The reply's answer to each of `count` numbered questions, None for one it gives no line."""
    answers = [None] * count
    for line in (reply or "").splitlines():
        match = NUMBERED.match(line)
        if match and 1 <= int(match[1]) <= count and answers[int(match[1]) - 1] is None:
            answers[int(match[1]) - 1] = match[2].strip()
    return answers


def reader_jobs(episode: dict, words: int) -> list[tuple[str, list[int]]]:
    """(piece of the session, indices of its answerable questions) for each piece that holds the value of one, each
    question in the piece of its fact's note."""
    session = episode["session"]
    starts = {note["attribute"]: note["value_span"][0] for note in episode["notes"] if note.get("value_span")}
    spans = piece_spans(
        session, words, [tuple(note["value_span"]) for note in episode["notes"] if note.get("value_span")]
    )
    asked = {}
    for index, question in enumerate(episode["questions"]):
        if question["kind"] != ABSENT and question["attribute"] in starts:
            at = starts[question["attribute"]]
            piece = next(i for i, (start, end) in enumerate(spans) if start <= at < end or i == len(spans) - 1)
            asked.setdefault(piece, []).append(index)
    return [(session[spans[piece][0] : spans[piece][1]], indices) for piece, indices in sorted(asked.items())]


def check_episode(
    episode: dict, reader: Client, finder: Client, words: int, find_tokens: int = FIND_TOKENS
) -> tuple[dict | None, Counter]:
    """The episode with the questions its readers settle, None when no answerable one is left, and the counts of
    questions kept, dropped and, when the finder's call fails, left unchecked (and out), by kind."""
    counts, kept, unchecked = Counter(), set(), set()
    for piece, asked in reader_jobs(episode, words):
        for _ in range(READS):
            indices = [index for index in asked if index not in kept]
            if not indices:
                break
            questions = [episode["questions"][index] for index in indices]
            reply = reader.reply(READ.format(text=piece, questions=numbered([q["text"] for q in questions])), 1500)
            for index, question, answer in zip(indices, questions, parse_numbered(reply, len(questions)), strict=True):
                if answer is not None and settles(answer, question["answer"]):
                    kept.add(index)
    absent = [index for index, question in enumerate(episode["questions"]) if question["kind"] == ABSENT]
    if absent:
        prompt = FIND.format(
            text=episode["session"], questions=numbered([episode["questions"][i]["text"] for i in absent])
        )
        found = parse_json(finder.reply(prompt, find_tokens))
        answered = set(found.get("answered") or []) if isinstance(found, dict) else None
        if answered is not None:
            kept |= {index for number, index in enumerate(absent, 1) if number not in answered}
        else:
            unchecked = set(absent)
    for index, question in enumerate(episode["questions"]):
        counts[("kept" if index in kept else "unchecked" if index in unchecked else "dropped", question["kind"])] += 1
    questions = [question for index, question in enumerate(episode["questions"]) if index in kept]
    if not any(question["kind"] != ABSENT for question in questions):
        return None, counts
    return episode | {"questions": questions}, counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("episodes", type=Path, help="a memory.text_facts jsonl")
    parser.add_argument("--reader", choices=tuple(BACKENDS), default="openrouter", help="answers from each piece")
    parser.add_argument("--finder", choices=tuple(BACKENDS), default="terra", help="checks unknowns on the whole text")
    parser.add_argument(
        "--finder-effort", choices=tuple(EFFORT_TOKENS), help="the reasoning effort of an OpenAI reasoning finder"
    )
    parser.add_argument("--piece-words", type=int, default=1500, help="the words of the piece a reader reads")
    parser.add_argument("--workers", type=int, default=32, help="episodes checked at once")
    parser.add_argument("--chunk", type=int, default=256, help="episodes written together")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    episodes = [json.loads(line) for line in args.episodes.read_text().splitlines() if line.strip()]
    backend, find_tokens = BACKENDS[args.finder], FIND_TOKENS
    if args.finder_effort:
        if not backend.reasoning_model:
            raise ValueError(f"--finder-effort sets an OpenAI reasoning model's effort, and {args.finder} is not one")
        backend = dataclasses.replace(backend, extra=backend.extra | {"reasoning_effort": args.finder_effort})
        find_tokens = EFFORT_TOKENS[args.finder_effort]
    reader, finder = Client(BACKENDS[args.reader], timeout=600), Client(backend, timeout=900)
    counts, written, started = Counter(), 0, time.monotonic()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(args.workers) as pool, args.out.open("w") as file:
        for start in range(0, len(episodes), args.chunk):
            chunk = episodes[start : start + args.chunk]
            for episode, episode_counts in pool.map(
                lambda episode: check_episode(episode, reader, finder, args.piece_words, find_tokens), chunk
            ):
                counts.update(episode_counts)
                if episode is not None:
                    file.write(json.dumps(episode) + "\n")
                    written += 1
            file.flush()
            logger.info(
                f"{min(start + args.chunk, len(episodes))} of {len(episodes)} episodes: {written} kept, "
                f"{(time.monotonic() - started) / 60:.1f} min, questions {dict(counts)}, reader "
                f"{dict(reader.usage)}, finder {dict(finder.usage)}"
            )


if __name__ == "__main__":
    main()
