"""Texts for memory.self_study from the UltraChat train_sft rows of a split (memory.passages.ultrachat_rows). A row
gives, picked at random, either its transcript, the turns as "User: ..." and "Assistant: ..." paragraphs up to the
turn that would pass --max-words, or its first reply alone when that fits. A text under --min-words is skipped. One JSON
line per text, {"text", "form"}:
    python -m memory.study_texts --split train --source data/raw/ultrachat_train_sft --texts 6000 \\
        --out data/datasets/memory_study/texts-train.jsonl
"""

import argparse
import json
import logging
import random
from collections.abc import Iterator
from pathlib import Path

from memory.domain_texts import transcript
from memory.passages import ultrachat_rows

logger = logging.getLogger(__name__)

FORMS = ("transcript", "reply")


def first_reply(messages: list[dict], max_words: int) -> str:
    """The conversation's first reply, or an empty text when it has none or it passes max_words."""
    reply = next((message["content"].strip() for message in messages if message["role"] == "assistant"), "")
    return reply if len(reply.split()) <= max_words else ""


def study_texts(rows: Iterator[list[dict]], rng: random.Random, min_words: int, max_words: int) -> Iterator[dict]:
    """Per row, its transcript or its first reply as {"text", "form"}, when the text has at least min_words."""
    for messages in rows:
        form = rng.choice(FORMS)
        text = transcript(messages, max_words) if form == "transcript" else first_reply(messages, max_words)
        if len(text.split()) >= min_words:
            yield {"text": text, "form": form}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=("train", "eval"), required=True)
    parser.add_argument("--source", type=Path, required=True, help="UltraChat train_sft folder")
    parser.add_argument("--texts", type=int, required=True)
    parser.add_argument("--min-words", type=int, default=100)
    parser.add_argument("--max-words", type=int, default=450)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    rng = random.Random(f"{args.split}-{args.seed}")
    texts = study_texts(ultrachat_rows(args.source, args.split), rng, args.min_words, args.max_words)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with args.out.open("w") as file:
        for text in texts:
            file.write(json.dumps(text) + "\n")
            written += 1
            if written == args.texts:
                break
    if written < args.texts:
        raise ValueError(f"{args.source} gives {written} texts of the {args.split} split, and {args.texts} were asked")
    logger.info(f"{written} texts in {args.out}")


if __name__ == "__main__":
    main()
