"""The offline GRPO training file from memory.rollouts' outputs: their episodes cut into episodes over the same session
and notes whose questions make at most --rows rows of memory.chat.build_batch (each question's answer and its policy
rows), since an episode's questions go through one forward, then shuffled, since datasets takes a jsonl's schema from
its first block. Runs in the Halo image:
    python -m memory.rollout_episodes rollouts-*.jsonl --out data/datasets/memory_grpo/rollouts-a-split.jsonl
"""

import argparse
import json
import logging
import random
from pathlib import Path

from halo.log import configure_cli_logging
from memory.chat import policy_rows

logger = logging.getLogger(__name__)


def split_by_rows(record: dict, rows: int) -> list[dict]:
    """The episode `record` as episodes over its session and notes holding its questions in order, each making at most
    `rows` rows; a question that alone makes more goes in an episode of its own."""
    parts, part, size = [], [], 0
    for question in record["questions"]:
        own = 1 + len(policy_rows(question))
        if part and size + own > rows:
            parts.append(part)
            part, size = [], 0
        part.append(question)
        size += own
    if part:
        parts.append(part)
    return [{**record, "questions": questions} for questions in parts]


def main() -> None:
    configure_cli_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("rollouts", type=Path, nargs="+", help="memory.rollouts outputs")
    parser.add_argument("--rows", type=int, default=40, help="the most rows of one episode's forward")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    episodes = [
        episode
        for path in args.rollouts
        for line in path.read_text().splitlines()
        for episode in split_by_rows(json.loads(line), args.rows)
    ]
    random.Random(args.seed).shuffle(episodes)
    args.out.write_text("".join(json.dumps(episode, ensure_ascii=False) + "\n" for episode in episodes))
    logger.info(f"{len(episodes)} episodes to {args.out}")


if __name__ == "__main__":
    main()
