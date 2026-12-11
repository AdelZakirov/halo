"""Documents written by models behind an API (memory.hosted) for the memory's text episodes: for each entity type of a
memory.profiles types file, a realistic document of that kind (a lab report, a release note, a court summary) about
made-up subjects and dense with invented facts, at a length drawn from LENGTHS, so that the texts cover every domain
and every length, the facts in them are nowhere in a model's weights, and each type's split carries over. One JSON line
per text, {"text", "form", "source", "words", "split"}:
    python -m memory.written_texts data/datasets/memory_profiles/types.jsonl --backend minimax-flash \\
        --out data/datasets/memory_written/texts-minimax.jsonl
"""

import argparse
import json
import logging
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from memory.hosted import BACKENDS, Client

logger = logging.getLogger(__name__)

LENGTHS = (50, 200, 450, 850)  # words asked for; a text is kept within half to twice its target
ASK = """Write a realistic {kind} from the field of {domain}, about {words} words long.

It is about made-up subjects: invent the names of people, organisations, places, products and anything else it \
mentions, and do not use real ones. Make it dense with specific facts a reader could be asked about later: names, \
numbers with units, dates, amounts, versions, codes, steps, reasons and claims. Write it as the document itself, in the \
form such a document takes (it may have a title, sections, a list, a table in plain text or a short piece of code), \
with no preface, no comment about it and no Markdown bold."""


def kept(text: str | None, target: int) -> str | None:
    """The text, stripped, when its word count is within half to twice the target, else None."""
    if not text:
        return None
    text = text.strip()
    return text if target / 2 <= len(text.split()) <= 2 * target else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("types", type=Path, help="a memory.profiles types jsonl")
    parser.add_argument("--backend", choices=tuple(BACKENDS), required=True)
    parser.add_argument("--per-type", type=int, default=2, help="documents per type, each at a length drawn anew")
    parser.add_argument("--workers", type=int, default=24, help="calls in flight at once")
    parser.add_argument("--chunk", type=int, default=128, help="documents written together")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    rng = random.Random(f"written-{args.backend}-{args.seed}")
    types = [json.loads(line) for line in args.types.read_text().splitlines()]
    jobs = [(row, rng.choice(LENGTHS)) for row in types for _ in range(args.per_type)]
    client = Client(BACKENDS[args.backend], timeout=900)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    started, written = time.monotonic(), 0
    with ThreadPoolExecutor(args.workers) as pool, args.out.open("w") as file:
        for start in range(0, len(jobs), args.chunk):
            chunk = jobs[start : start + args.chunk]
            replies = pool.map(
                lambda job: client.reply(
                    ASK.format(kind=job[0]["kind"], domain=job[0]["domain"], words=job[1]), 16000
                ),
                chunk,
            )
            for (row, words), reply in zip(chunk, replies, strict=True):
                text = kept(reply, words)
                if text is not None:
                    record = {"text": text, "form": row["domain"], "source": client.backend.model}
                    file.write(json.dumps(record | {"words": len(text.split()), "split": row["split"]}) + "\n")
                    written += 1
            file.flush()
            logger.info(
                f"{min(start + args.chunk, len(jobs))} of {len(jobs)} documents: {written} kept, "
                f"{(time.monotonic() - started) / 60:.1f} min, {dict(client.usage)}"
            )


if __name__ == "__main__":
    main()
