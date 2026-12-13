"""One shuffled jsonl of memory episodes from several, a given number drawn from each (all of a file with 0), so that a
run continued on new episodes also replays the ones its model was trained on:
    python -m memory.replay_mix data/datasets/memory_persona/train-persona-asked.jsonl:0 \\
        data/datasets/memory_key/train-key-gate-12k.jsonl:9000 --out data/datasets/memory_persona/train-persona-mix.jsonl
"""

import argparse
import json
import logging
import random
from pathlib import Path

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sources", nargs="+", help="<jsonl>:<episodes to draw, 0 for all>")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    rng = random.Random(args.seed)
    episodes = []
    for source in args.sources:
        path, count = source.rsplit(":", 1)
        lines = Path(path).read_text().splitlines()
        episodes += rng.sample(lines, int(count)) if int(count) else lines
    # datasets reads its schema from the first block of rows, so every kind of episode must come early
    rng.shuffle(episodes)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(json.loads(line)) + "\n" for line in episodes))
    logger.info(f"{len(episodes)} episodes in {args.out}")


if __name__ == "__main__":
    main()
