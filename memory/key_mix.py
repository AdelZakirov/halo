"""The training file of mini-memory-l3-key.yaml: a mix's episodes that are not about a text (notes, people, profiles,
self-study), with its text episodes replaced by memory.text_facts --style key episodes, those over --max-words words
and over --max-tokens tokens left out so that each is written in one piece and its backward fits an H200; shuffled,
since datasets reads its schema from the first block. Also cuts a file to its episodes within both limits (--eval). A
text episode is one whose questions are about the subject `text`:
    python -m memory.key_mix data/datasets/memory_people/train-notes-mix.jsonl \\
        --key data/datasets/memory_key/train-key-short.jsonl data/datasets/memory_key/train-key-long.jsonl \\
        --max-words 8000 --out data/datasets/memory_key/train-key-mix.jsonl
    python -m memory.key_mix data/datasets/memory_key/train-key-mix.jsonl --eval --max-words 8000 --max-tokens 12000 \\
        --out data/datasets/memory_key/train-key-mix-12k.jsonl
With --chunk-words (the run's write_chunk_words) --max-tokens checks each piece a session is written in, and
--key-repeat copies a --key file's episodes, so the long texts take a larger share:
    python -m memory.key_mix data/datasets/memory_people/train-notes-mix.jsonl \\
        --key data/datasets/memory_key/train-key-short.jsonl data/datasets/memory_key/train-key-long.jsonl \\
        --key-repeat 1 4 --max-words 24000 --max-tokens 12000 --chunk-words 8000 \\
        --out data/datasets/memory_key/train-key-longmix.jsonl
"""

import argparse
import json
import logging
import random
from collections import Counter
from pathlib import Path

from tokenizers import Tokenizer

from memory.long_episodes import piece_spans
from memory.text_facts import TEXT_SUBJECT

logger = logging.getLogger(__name__)


def is_text_episode(episode: dict) -> bool:
    return any(question.get("person") == TEXT_SUBJECT for question in episode["questions"])


def build_fits(max_words: int, max_tokens: int, tokenizer: str, chunk_words: int = 0):
    """Whether an episode's session is at most max_words words and, with max_tokens, each piece it is written in
    (piece_spans of chunk_words words; 0: the whole session) at most that many tokens: a text of digits, code or a rare
    script runs to several tokens a word."""
    counter = Tokenizer.from_pretrained(tokenizer) if max_tokens else None

    def fits(episode: dict) -> bool:
        session = episode["session"]
        if len(session.split()) > max_words:
            return False
        if counter is None:
            return True
        spans = piece_spans(session, chunk_words) if chunk_words else [(0, len(session))]
        return all(len(counter.encode(session[start:end]).ids) <= max_tokens for start, end in spans)

    return fits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "mix", type=Path, help="a training jsonl whose text episodes are replaced; with --eval, the file cut"
    )
    parser.add_argument("--key", type=Path, nargs="*", default=[], help="memory.text_facts --style key outputs")
    parser.add_argument(
        "--key-repeat", type=int, nargs="*", default=[], help="copies of each --key file's episodes, one per file"
    )
    parser.add_argument("--max-words", type=int, default=20000, help="the most words of a text episode's session")
    parser.add_argument("--max-tokens", type=int, default=0, help="the most tokens of a piece; 0 counts none")
    parser.add_argument(
        "--chunk-words", type=int, default=0, help="the run's write_chunk_words, whose pieces --max-tokens checks"
    )
    parser.add_argument(
        "--tokenizer", default="thinkingmachines/Inkling-2-Mini", help="the Hub tokenizer --max-tokens counts with"
    )
    parser.add_argument("--eval", action="store_true", help="only cut the file to episodes within the limits")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    episodes = [json.loads(line) for line in args.mix.read_text().splitlines()]
    counts = Counter()
    if args.key_repeat and len(args.key_repeat) != len(args.key):
        raise ValueError(f"--key-repeat gives {len(args.key_repeat)} counts for {len(args.key)} --key files")
    fits = build_fits(args.max_words, args.max_tokens, args.tokenizer, args.chunk_words)
    if args.eval:
        kept = [episode for episode in episodes if fits(episode)]
        counts.update(kept=len(kept), dropped=len(episodes) - len(kept))
    else:
        kept = [episode for episode in episodes if not is_text_episode(episode)]
        counts.update(mix_kept=len(kept), mix_text_dropped=len(episodes) - len(kept))
        for path, repeat in zip(args.key, args.key_repeat or [1] * len(args.key), strict=True):
            for line in path.read_text().splitlines():
                episode = json.loads(line)
                kept_here = fits(episode)
                counts.update({f"{path.stem}_kept" if kept_here else f"{path.stem}_too_long": 1})
                if kept_here:
                    kept.extend([episode] * repeat)
        random.Random(args.seed).shuffle(kept)
    args.out.write_text("".join(json.dumps(episode) + "\n" for episode in kept))
    logger.info(f"{len(kept)} episodes to {args.out}: {dict(counts)}")


if __name__ == "__main__":
    main()
