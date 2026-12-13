"""Finds the evaluation texts that overlap the training data and writes the evaluation sets without them. A text
overlaps when one training text holds more than --share of its 12-word spans (every third span, lowercased words):
    python -m memory.overlap --eval data/datasets/memory_key/eval-key-*.jsonl \
        --train data/datasets/memory_key/train-key-longmix.jsonl ... --out /tmp/eval-clean/memory_key
"""

import argparse
import hashlib
import json
import logging
import re
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

from halo.log import configure_cli_logging

logger = logging.getLogger(__name__)

SPAN_WORDS = 12


def spans(text: str, step: int = 1) -> set[bytes]:
    """Hashes of the text's 12-word spans, every `step`-th one."""
    words = re.findall(r"\w+", text.lower())
    return {
        hashlib.md5(" ".join(words[i : i + SPAN_WORDS]).encode()).digest()[:8]
        for i in range(0, max(1, len(words) - SPAN_WORDS + 1), step)
    }


def _texts(record) -> Iterator[str]:
    """Every string of a training record longer than 200 characters, at any depth."""
    if isinstance(record, str):
        if len(record) > 200:
            yield record
    elif isinstance(record, dict):
        for value in record.values():
            yield from _texts(value)
    elif isinstance(record, list):
        for value in record:
            yield from _texts(value)


def find_overlaps(eval_files: list[Path], train_files: list[Path], share: float) -> dict[tuple[str, int], float]:
    """(eval file name, episode index) -> the largest share of its first session's spans one training text holds,
    for every episode above `share`."""
    index, sizes = defaultdict(set), {}
    for path in eval_files:
        for i, line in enumerate(path.open()):
            key = (path.name, i)
            held = spans(json.loads(line)["session"], step=3)
            sizes[key] = len(held)
            for span in held:
                index[span].add(key)
    worst = {}
    for path in train_files:
        for line in path.open():
            for text in _texts(json.loads(line)):
                counts = defaultdict(int)
                for span in spans(text):
                    for key in index.get(span, ()):
                        counts[key] += 1
                for key, count in counts.items():
                    if count / sizes[key] > max(share, worst.get(key, 0.0)):
                        worst[key] = count / sizes[key]
    return worst


def main() -> None:
    configure_cli_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eval", type=Path, nargs="+", required=True)
    parser.add_argument("--train", type=Path, nargs="+", required=True)
    parser.add_argument("--share", type=float, default=0.05)
    parser.add_argument("--out", type=Path, required=True, help="where the evaluation sets without them go")
    args = parser.parse_args()
    worst = find_overlaps(args.eval, args.train, args.share)
    args.out.mkdir(parents=True, exist_ok=True)
    for path in args.eval:
        lines = path.read_text().splitlines(keepends=True)
        (args.out / path.name).write_text("".join(line for i, line in enumerate(lines) if (path.name, i) not in worst))
    report = [{"file": name, "episode": i, "share": round(value, 4)} for (name, i), value in sorted(worst.items())]
    (args.out / "overlap.json").write_text(json.dumps(report, indent=1))
    for row in report:
        logger.info(json.dumps(row))
    logger.info(f"{len(report)} of {sum(1 for path in args.eval for _ in path.open())} evaluation texts dropped")


if __name__ == "__main__":
    main()
