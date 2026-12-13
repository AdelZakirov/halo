"""Ordinary questions with the base model's own replies, for memory episodes to ask beside the questions about the
memory (`asked_chat`, built by memory.chat), so that a model holding a memory still answers what the memory does not
hold as Inkling-2-Mini would: general knowledge, writing, advice, how-to, and requests in the first person that look
up nothing ("What should I name my new dog?"). One model behind an API (memory.hosted) writes the questions, twenty a
call, and Inkling-2-Mini (--reply-backend) replies; one JSON line per exchange:
    python -m memory.own_replies --questions 4000 --out data/datasets/memory_persona/own-replies.jsonl
`--attach EPISODES` then gives each episode of a jsonl one exchange as its `asked_chat`, drawn without replacement
while the exchanges last:
    python -m memory.own_replies --attach data/datasets/memory_persona/train-persona.jsonl \\
        --exchanges data/datasets/memory_persona/own-replies.jsonl \\
        --out data/datasets/memory_persona/train-persona-asked.jsonl
"""

import argparse
import json
import logging
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from memory.hosted import BACKENDS, Client
from memory.profiles import parse_json

logger = logging.getLogger(__name__)

PER_CALL = 20
KINDS = (
    "general knowledge with a one-word or one-line answer (capitals, science, history, geography)",
    "short creative writing (a haiku, a limerick, a two-line toast, a product slogan)",
    "practical how-to (cooking, cleaning, fixing, travel, health habits)",
    'advice in the first person that needs nothing the assistant was told before ("What should I name my new dog?", '
    '"How do I tell my boss I need a day off?")',
    "simple math, unit conversion or date arithmetic",
    "a short coding or spreadsheet question",
    "definitions and explanations of a word or idea in one or two sentences",
    "recommendations (books, films, games, places) without personal context",
)
ASK = """Write {count} different questions or requests a person might type to a chat assistant, of this kind: {kind}. \
Vary length, tone and topic; some casual, some formal. Each must be answerable without knowing anything about the \
person. Reply with JSON only: {{"questions": ["...", ...]}}"""


def _questions(writer: Client, rng: random.Random, count: int, workers: int) -> list[str]:
    kinds = [rng.choice(KINDS) for _ in range(-(-count // PER_CALL))]
    with ThreadPoolExecutor(workers) as pool:
        replies = pool.map(lambda kind: writer.reply(ASK.format(count=PER_CALL, kind=kind), 2000, 1.0), kinds)
        parsed = [parse_json(reply) for reply in replies]
    questions = {q.strip() for reply in parsed if reply for q in reply.get("questions") or [] if isinstance(q, str)}
    return sorted(question for question in questions if question)[:count]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--questions", type=int, default=4000)
    parser.add_argument("--writer-backend", choices=tuple(BACKENDS), default="gpt4o")
    parser.add_argument("--reply-backend", choices=tuple(BACKENDS), default="hf")
    parser.add_argument(
        "--max-tokens", type=int, default=700, help="a reply's tokens at most; memory.chat cuts at 768"
    )
    parser.add_argument("--attach", type=Path, help="a jsonl of episodes to give an asked_chat each")
    parser.add_argument("--exchanges", type=Path, help="with --attach: this script's output")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.attach:
        exchanges = [json.loads(line)["messages"] for line in args.exchanges.open()]
        rng.shuffle(exchanges)
        with args.attach.open() as episodes, args.out.open("w") as out:
            for index, line in enumerate(episodes):
                episode = json.loads(line)
                out.write(json.dumps(episode | ({"asked_chat": exchanges[index]} if index < len(exchanges) else {})))
                out.write("\n")
        return
    started = time.monotonic()
    writer, replier = Client(BACKENDS[args.writer_backend]), Client(BACKENDS[args.reply_backend])
    questions = _questions(writer, rng, args.questions, args.workers)
    logger.info(f"{len(questions)} questions, {dict(writer.usage)}")
    kept = 0
    with ThreadPoolExecutor(args.workers) as pool, args.out.open("w") as out:
        replies = pool.map(lambda question: replier.reply(question, args.max_tokens), questions)
        for question, reply in zip(questions, replies, strict=True):
            if reply and reply.strip():
                exchange = [{"role": "user", "content": question}, {"role": "assistant", "content": reply.strip()}]
                out.write(json.dumps({"messages": exchange}) + "\n")
                kept += 1
    logger.info(f"{kept} exchanges, {(time.monotonic() - started) / 60:.1f} min, {dict(replier.usage)}")


if __name__ == "__main__":
    main()
