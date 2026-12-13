"""Ordinary conversations added to memory episodes, so that training on the memory keeps the model's ordinary replies:
each episode gets the first exchange of one UltraChat conversation as the start of its first session, before the
notes (`chat`), and the first exchange of another, asked in its second session with the reply labelled
(`asked_chat`); memory.chat builds both. Conversations come from the UltraChat train_sft rows of the split
(memory.passages.ultrachat_rows) whose first message and reply are short enough:
    python -m memory.chats --records data/datasets/memory_people/train-f16.jsonl --split train \\
        --source data/raw/ultrachat_train_sft --out data/datasets/memory_people/train-f16-chat.jsonl
"""

import argparse
import json
import logging
import random
from pathlib import Path

from memory.passages import ultrachat_rows

logger = logging.getLogger(__name__)

MAX_QUESTION_CHARS, MAX_REPLY_CHARS = 1000, 1500


def ultrachat_exchanges(folder: Path, split: str) -> list[list[dict]]:
    """The first user message and reply of each UltraChat train_sft row of the split, when the message has at most
    MAX_QUESTION_CHARS characters and the reply at most MAX_REPLY_CHARS."""
    exchanges = []
    for messages in ultrachat_rows(folder, split):
        if len(messages) < 2 or [message["role"] for message in messages[:2]] != ["user", "assistant"]:
            continue
        question, reply = (message["content"].strip() for message in messages[:2])
        if question and reply and len(question) <= MAX_QUESTION_CHARS and len(reply) <= MAX_REPLY_CHARS:
            exchanges.append([{"role": "user", "content": question}, {"role": "assistant", "content": reply}])
    return exchanges


def with_chats(record: dict, rng: random.Random, exchanges: list[list[dict]]) -> dict:
    """The episode with two different exchanges: `chat` opens its first session, `asked_chat` is asked in its
    second."""
    opening, asked = rng.sample(exchanges, 2)
    return record | {"chat": opening, "asked_chat": asked}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--records", type=Path, required=True, help="a jsonl of memory episodes")
    parser.add_argument("--split", choices=("train", "eval"), required=True, help="the UltraChat rows to draw from")
    parser.add_argument("--source", type=Path, required=True, help="the folder of UltraChat train_sft parquet files")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    exchanges = ultrachat_exchanges(args.source, args.split)
    logger.info(f"{len(exchanges)} exchanges")
    rng = random.Random(f"{args.split}-chats-{args.seed}")
    with args.records.open() as records, args.out.open("w") as out:
        for line in records:
            out.write(json.dumps(with_chats(json.loads(line), rng, exchanges)) + "\n")


if __name__ == "__main__":
    main()
