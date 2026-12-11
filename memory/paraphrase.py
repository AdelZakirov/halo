"""Paraphrased memory.people episodes, to check whether a run's memory finds a fact by its meaning or by the wording of
the sentence that stated it. Inkling-2-Mini (memory.hosted) rewrites each note of the first session and each question
in other words, keeping every name and value it holds verbatim. A rewrite that loses one, spans lines or repeats the
sentence is asked again at temperature 0.8; after the last try the sentence stays as it was, and is counted. Writes the
same episodes four times for memory.answer --records: original.jsonl, notes.jsonl (the notes rewritten),
questions.jsonl and both.jsonl:
    python -m memory.paraphrase --episodes 100 --out data/datasets/memory_paraphrase
"""

import argparse
import json
import logging
import random
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from difflib import SequenceMatcher
from pathlib import Path

from memory.hosted import BACKENDS, Client
from memory.people import Episode, build_episode, names_of

logger = logging.getLogger(__name__)

REWRITE = (
    "Rewrite the {what} below in other words and with a different structure, so that it {means} exactly the same "
    "thing. {keep}Write only the new {what}.\n\n{text}"
)
TRIES = 4  # the first greedy, the rest at temperature 0.8
ECHO = re.compile(r"\b(?:new (?:sentence|question)|rewrite|write only)\b", re.IGNORECASE)
VARIANTS = {"original": (False, False), "notes": (True, False), "questions": (False, True), "both": (True, True)}


def holds(rewrite: str | None, text: str, names: list[str], values: list[str]) -> bool:
    """Whether a rewrite is one line that neither holds the text nor echoes the request and keeps each name and each
    value, a value after a space as memory.chat tokenizes it or at the start, where the session's space before the
    sentence comes first."""
    return (
        bool(rewrite)
        and "\n" not in rewrite
        and text.lower().strip(" .?") not in rewrite.lower()
        and not ECHO.search(rewrite)
        and all(name in rewrite for name in names)
        and all(" " + value in " " + rewrite for value in values)
    )


def rewrite(client: Client, text: str, question: bool, names: list[str], values: list[str]) -> str | None:
    """Mini's rewrite of a note or a question that holds, or None when none of TRIES does."""
    kept = names + values
    keep = f"Keep these words exactly as they are: {'; '.join(kept)}. " if kept else ""
    what, means = ("question", "asks") if question else ("sentence", "says")
    content = REWRITE.format(what=what, means=means, keep=keep, text=text)
    for attempt in range(TRIES):
        reply = client.reply(content, max_tokens=120, temperature=0.0 if attempt == 0 else 0.8)
        if holds(reply, text, names, values):
            return reply
    return None


def variants_of(episode: Episode, notes: list[str], questions: list[str]) -> dict[str, Episode]:
    """The episode under each name of VARIANTS, with the given texts in place of its notes', its questions' or both,
    each value's start found again in its note's new text."""
    new_notes = tuple(
        replace(note, text=text, value_at=None if note.value is None else (" " + text).index(" " + note.value))
        for note, text in zip(episode.notes, notes, strict=True)
    )
    new_questions = tuple(
        replace(question, text=text) for question, text in zip(episode.questions, questions, strict=True)
    )
    return {
        name: Episode(new_notes if on_notes else episode.notes, new_questions if on_questions else episode.questions)
        for name, (on_notes, on_questions) in VARIANTS.items()
    }


def _similarity(old: str, new: str) -> float:
    return SequenceMatcher(None, old.lower().split(), new.lower().split()).ratio()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--facts", type=int, default=16)
    parser.add_argument("--split", choices=("train", "eval"), default="eval")
    parser.add_argument("--seed", type=int, default=0, help="draws the episodes")
    parser.add_argument("--backend", choices=tuple(BACKENDS), default="openrouter")
    parser.add_argument("--workers", type=int, default=32, help="calls in flight at once")
    parser.add_argument("--out", type=Path, required=True, help="the folder of the four files")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    rng = random.Random(args.seed)
    episodes = [build_episode(rng, args.facts, args.split) for _ in range(args.episodes)]
    names = names_of(args.split)
    asks = []  # (text, is a question, names, values) of every note and question, in episode order
    for episode in episodes:
        values = sorted({note.value for note in episode.notes if note.value}, key=len, reverse=True)
        for note in episode.notes:
            held = [value for value in values if " " + value in note.text]
            asks.append((note.text, False, [name for name in names if name in note.text], held))
        asks += [(question.text, True, [question.person], []) for question in episode.questions]
    client = Client(BACKENDS[args.backend])
    with ThreadPoolExecutor(args.workers) as pool:
        rewrites = list(pool.map(lambda ask: rewrite(client, *ask), asks))
    texts = [rewrite or text for rewrite, (text, *_) in zip(rewrites, asks, strict=True)]
    variants, at = {name: [] for name in VARIANTS}, 0
    for episode in episodes:
        notes_end = at + len(episode.notes)
        end = notes_end + len(episode.questions)
        for name, variant in variants_of(episode, texts[at:notes_end], texts[notes_end:end]).items():
            variants[name].append(variant.record())
        at = end
    args.out.mkdir(parents=True, exist_ok=True)
    for name, records in variants.items():
        (args.out / f"{name}.jsonl").write_text("".join(json.dumps(record) + "\n" for record in records))
    for question in (False, True):
        pairs = [(ask[0], done) for ask, done in zip(asks, rewrites, strict=True) if ask[1] == question]
        kept = [_similarity(old, done) for old, done in pairs if done]
        logger.info(
            f"{'questions' if question else 'notes'}: {len(kept)} of {len(pairs)} rewritten, word similarity to the "
            f"original {sum(kept) / max(1, len(kept)):.3f}"
        )
    logger.info(f"{dict(client.usage)}")


if __name__ == "__main__":
    main()
