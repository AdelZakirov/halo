"""Episodes whose notes also hold passages that people wrote, for the memory's test on long texts. The second session
asks for a passage word for word (`passage`), for its rest after its first words (`passage_rest`) and, for a passage
that comes with questions of its own, for a detail in it (`passage_detail`). Passages come from the assistant replies
of UltraChat's train_sft (a folder of its parquet files; row index modulo 4 splits train from eval) or from a jsonl of
written messages (memory.letters), all of whose lines go to the split asked for:
    python -m memory.passages --split eval --facts 16 --passages 4 --source data/raw/ultrachat_train_sft \
        --episodes 200 --out data/datasets/memory_people/eval-f16-p4.jsonl
"""

import argparse
import json
import logging
import random
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq

from memory.people import Episode, Note, Question, build_episode, split_of

logger = logging.getLogger(__name__)

PASSAGE_KINDS = ("passage", "passage_rest", "passage_detail")
# Words in a passage, per length bucket; an episode draws its passages' buckets uniformly.
LENGTHS = ((8, 20), (21, 40), (41, 70), (71, 110))
REST_FROM = (3, 5)  # the words of a passage that a passage_rest question quotes
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
PROSE = re.compile(r"[A-Za-z0-9 ,.;:!?'()%$&/-]+")

INTROS = (
    "{name} sent me this message: ",
    "{name} wrote to me: ",
    "Here is what {name} wrote: ",
    "{name} left me a note: ",
    "{name} texted me this: ",
    "{name} emailed me: ",
    "This is what {name} wrote to me: ",
    "A message came from {name}: ",
)
WHOLE = (
    "What did {name} write to me?",
    "What was {name}'s message, word for word?",
    "Repeat {name}'s message.",
    "What exactly did {name} write?",
    "Quote {name}'s message.",
    "Tell me word for word what {name} wrote.",
    "What did {name}'s message say exactly?",
    "Recite the message from {name}.",
)
REST = (
    '{name}\'s message started with "{start}". How did it go on?',
    'Continue {name}\'s message after "{start}".',
    'After "{start}", what did {name} write next?',
    '{name} wrote "{start}" and then what?',
)


@dataclass(frozen=True)
class Passage:
    """A passage's text, its words separated by single spaces, and its detail questions: (question with {name} for
    the writer, an answer that stands in the text)."""

    text: str
    details: tuple[tuple[str, str], ...] = ()


def bucket_of(words: int) -> int | None:
    """The LENGTHS bucket a passage of `words` words falls in, None outside them all."""
    return next((bucket for bucket, (low, high) in enumerate(LENGTHS) if low <= words <= high), None)


def prose_paragraphs(reply: str) -> Iterator[str]:
    """The paragraphs of a reply that are one line of plain prose: no list, heading, code or quotation marks, no
    colon at the end, and nothing about being an AI."""
    for paragraph in reply.split("\n\n"):
        paragraph = paragraph.strip()
        if (
            "\n" in paragraph
            or not PROSE.fullmatch(paragraph)
            or not paragraph[:1].isupper()
            or paragraph[-1] not in ".!?"
            or re.search(r"\bAI\b", paragraph)
        ):
            continue
        yield " ".join(paragraph.split())


def ultrachat_rows(folder: Path, split: str) -> Iterator[list[dict]]:
    """The messages of each row of the UltraChat train_sft parquet files in `folder` that belongs to the split: row
    index 3 modulo 4 to eval, the rest to train."""
    files = sorted(folder.glob("train_sft-*.parquet"))
    rows = (row for file in files for row in pq.read_table(file, columns=["messages"]).column("messages").to_pylist())
    for index, messages in enumerate(rows):
        if (index % 4 == 3) == (split == "eval"):
            yield messages


def ultrachat_passages(folder: Path, split: str) -> dict[int, list[Passage]]:
    """Per LENGTHS bucket, passages from the first assistant reply of each UltraChat train_sft row of the split: the
    first sentences of a prose paragraph, as many as put the passage in the bucket, at most one per bucket and row."""
    passages = {bucket: [] for bucket in range(len(LENGTHS))}
    for messages in ultrachat_rows(folder, split):
        reply = next((message["content"] for message in messages if message["role"] == "assistant"), "")
        taken = set()
        for paragraph in prose_paragraphs(reply):
            sentences = SENTENCE_END.split(paragraph)
            for end in range(1, len(sentences) + 1):
                text = " ".join(sentences[:end])
                bucket = bucket_of(len(text.split()))
                if bucket is not None and bucket not in taken:
                    passages[bucket].append(Passage(text))
                    taken.add(bucket)
    return passages


def letter_passages(path: Path) -> dict[int, list[Passage]]:
    """Per LENGTHS bucket, the messages of a memory.letters jsonl, each with its detail questions."""
    passages = {bucket: [] for bucket in range(len(LENGTHS))}
    for line in path.read_text().splitlines():
        letter = json.loads(line)
        text = " ".join(letter["text"].split())
        bucket = bucket_of(len(text.split()))
        if bucket is not None:
            details = tuple((q["question"], q["answer"]) for q in letter["questions"])
            passages[bucket].append(Passage(text, details))
    return passages


def load_passages(source: Path, split: str) -> dict[int, list[Passage]]:
    """Passages per LENGTHS bucket from a folder of UltraChat parquet files or from a memory.letters jsonl."""
    passages = letter_passages(source) if source.suffix == ".jsonl" else ultrachat_passages(source, split)
    if not any(passages.values()):
        raise ValueError(f"{source} holds no passage of {LENGTHS[0][0]} to {LENGTHS[-1][1]} words")
    return passages


def build_passage_episode(
    rng: random.Random, facts: int, split: str, passages: dict[int, list[Passage]], count: int
) -> Episode:
    """A memory.people episode of `facts` facts whose notes also hold `count` passages, each by a different person
    with stated facts, put among the notes at random. Each passage is asked for whole, for its rest after its first
    REST_FROM words, and for each of its details."""
    episode = build_episode(rng, facts, split)
    cast = sorted({note.person for note in episode.notes if note.kind == "state"})
    if count > len(cast):
        raise ValueError(f"{count} passages need as many people with facts, and {facts} facts give {len(cast)}")
    buckets = [bucket for bucket, found in passages.items() if found]
    notes, questions = list(episode.notes), list(episode.questions)
    for person in rng.sample(cast, count):
        passage = rng.choice(passages[rng.choice(buckets)])
        intro = rng.choice(split_of(INTROS, split)).format(name=person)
        notes.insert(rng.randint(0, len(notes)), Note(intro + passage.text, "passage", person, "passage",
                                                      passage.text, len(intro)))  # fmt: skip
        whole = rng.choice(split_of(WHOLE, split)).format(name=person)
        questions.append(Question(whole, passage.text, "passage", person, "passage"))
        words = passage.text.split(" ")
        cut = rng.randint(*REST_FROM)
        rest = rng.choice(split_of(REST, split)).format(name=person, start=" ".join(words[:cut]))
        questions.append(Question(rest, " ".join(words[cut:]), "passage_rest", person, "passage"))
        for question, answer in passage.details:
            questions.append(Question(question.replace("{name}", person), answer, "passage_detail", person, "passage"))
    rng.shuffle(questions)
    return Episode(tuple(notes), tuple(questions))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=("train", "eval"), required=True)
    parser.add_argument("--facts", type=int, required=True)
    parser.add_argument("--passages", type=int, required=True, help="passages in each episode's notes")
    parser.add_argument(
        "--source", type=Path, required=True, help="UltraChat train_sft folder or memory.letters jsonl"
    )
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    passages = load_passages(args.source, args.split)
    logger.info(f"passages per length: { {LENGTHS[bucket]: len(found) for bucket, found in passages.items()} }")
    rng = random.Random(f"{args.split}-{args.facts}-{args.passages}-{args.seed}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as file:
        for _ in range(args.episodes):
            episode = build_passage_episode(rng, args.facts, args.split, passages, args.passages)
            file.write(json.dumps(episode.record()) + "\n")


if __name__ == "__main__":
    main()
