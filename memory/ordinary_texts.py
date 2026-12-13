"""The training file of a gate run that also closes on texts unlike any conversation: a memory training file whose
episodes each get, with chance --share, an `asked_text` (memory.chat) cut from one of three pools in turn: Python
code (the standard library's own modules under --code-root), and English and Russian Wikipedia articles (the
datasets-server rows of wikimedia/wikipedia that --wiki-en and --wiki-ru hold). None of it is Halo's code or docs,
on which memory.gate_check measures the gate:
    python -m memory.ordinary_texts data/datasets/memory_key/train-key-mix.jsonl --code-root /usr/lib/python3.10 \\
        --wiki-en data/raw/wiki_en --wiki-ru data/raw/wiki_ru --out data/datasets/memory_key/train-key-gate.jsonl
"""

import argparse
import json
import logging
import random
from collections import Counter
from pathlib import Path

logger = logging.getLogger(__name__)


def code_pieces(root: Path, chars: int) -> list[str]:
    """Every module under root, its tests left out, cut into pieces of `chars` characters, the shorter last piece of
    a module kept when it holds at least a quarter of that."""
    pieces = []
    for path in sorted(root.rglob("*.py")):
        if "test" in path.parts or "tests" in path.parts or path.name.startswith("test_"):
            continue
        text = path.read_text(errors="replace")
        pieces += [text[start : start + chars] for start in range(0, len(text), chars)]
    return [piece for piece in pieces if len(piece) >= chars // 4]


def wiki_pieces(folder: Path, chars: int) -> list[str]:
    """The first `chars` characters of each article in the datasets-server rows files under folder, articles shorter
    than a quarter of that left out."""
    pieces = []
    for path in sorted(folder.glob("rows-*.json")):
        try:
            rows = json.loads(path.read_text()).get("rows", [])
        except json.JSONDecodeError:
            continue  # a rate-limited request saved its error page
        pieces += [row["row"]["text"][:chars] for row in rows if len(row["row"]["text"]) >= chars // 4]
    return pieces


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mix", type=Path, help="the memory training jsonl whose episodes get the texts")
    parser.add_argument("--code-root", type=Path, required=True)
    parser.add_argument("--wiki-en", type=Path, required=True)
    parser.add_argument("--wiki-ru", type=Path, required=True)
    parser.add_argument("--share", type=float, default=0.5, help="the chance that an episode gets a text")
    parser.add_argument("--chars", type=int, default=3000, help="a text's most characters")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    pools = {
        "code": code_pieces(args.code_root, args.chars),
        "english": wiki_pieces(args.wiki_en, args.chars),
        "russian": wiki_pieces(args.wiki_ru, args.chars),
    }
    for kind, pool in pools.items():
        if not pool:
            raise ValueError(f"the {kind} pool is empty: check its source")
    rng = random.Random(args.seed)
    for pool in pools.values():
        rng.shuffle(pool)
    kinds, counts, used = list(pools), Counter(), Counter()
    lines = []
    for line in args.mix.read_text().splitlines():
        episode = json.loads(line)
        if rng.random() < args.share:
            kind = kinds[counts.total() % len(kinds)]
            pool = pools[kind]
            episode["asked_text"] = pool[used[kind] % len(pool)]
            used[kind] += 1
            counts[kind] += 1
        lines.append(json.dumps(episode) + "\n")
    args.out.write_text("".join(lines))
    sizes = {kind: len(pool) for kind, pool in pools.items()}
    logger.info(f"{len(lines)} episodes to {args.out}; texts given {dict(counts)} from pools of {sizes}")


if __name__ == "__main__":
    main()
