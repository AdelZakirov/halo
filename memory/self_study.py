"""Self-study episodes for the memory, as in Cartridges (Eyuboglu et al., 2025): for each text of a memory.study_texts
file, Inkling-2-Mini writes questions that a reader might later ask about it, and answers each with the text before
the question in one message, as memory.chat's mode `context` asks it. The text is the episode's first session and
each answered question one of kind `study`; memory.mini trains a memory on them toward the model that reads the text
(answer_target teacher). Mini runs behind an API (memory.hosted), greedy and without reasoning; a reply cut at its
token limit, or a call that still fails after its retries, is dropped and counted. With --window-words a long text is
studied window by window (memory.long_episodes.windows): Mini asks and answers about each window alone, and each
question records where its window starts (`position`); the teacher in training still reads the whole text:
    python -m memory.self_study data/datasets/memory_study/texts-train.jsonl \\
        --out data/datasets/memory_study/train-study.jsonl
"""

import argparse
import json
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from memory.hosted import BACKENDS, Client
from memory.long_episodes import windows
from memory.people import in_context

logger = logging.getLogger(__name__)

STUDY_KIND = "study"
ASK = (
    "Read the text below. Then write {count} different questions about it that someone who read it might ask later: "
    "about its main point and about its details, such as names, numbers, steps, reasons and claims. Each question "
    "must be answerable from the text alone. Write one question per line, with no numbering and nothing else.\n\n"
    "{text}"
)
LIST_MARK = re.compile(r"^\s*(?:\d+[.)]|[-*•])\s*")
QUESTION_TOKENS = 256  # a question list cut here is dropped


def parse_questions(reply: str, count: int) -> list[str]:
    """The first `count` distinct lines of a reply that end with a question mark, their list marks removed."""
    questions = []
    for line in reply.splitlines():
        question = LIST_MARK.sub("", line).strip()
        if question.endswith("?") and question not in questions:
            questions.append(question)
    return questions[:count]


def study_episodes(
    client: Client, pool: ThreadPoolExecutor, texts: list[dict], args: argparse.Namespace
) -> list[dict]:
    """The episode of each text with at least one answered question: {"session", "form", "notes", "questions"}."""
    parts = [
        (index, part)
        for index, text in enumerate(texts)
        for part in (windows(text["text"], args.window_words) if args.window_words else [text["text"]])
    ]
    asked = pool.map(lambda part: client.reply(ASK.format(count=args.questions, text=part[1]), QUESTION_TOKENS), parts)
    rows = [
        (index, part, question)
        for (index, part), reply in zip(parts, asked, strict=True)
        for question in parse_questions(reply or "", args.questions)
    ]
    answers = pool.map(lambda row: client.reply(in_context(row[1], row[2]), args.max_tokens), rows)
    questions = {}
    for (index, part, question), answer in zip(rows, answers, strict=True):
        if answer:
            entry = {"text": question, "answer": answer, "kind": STUDY_KIND, "person": None, "attribute": None}
            if args.window_words:
                entry["position"] = round(texts[index]["text"].index(part) / len(texts[index]["text"]), 4)
            questions.setdefault(index, []).append(entry)
    return [
        {"session": text["text"], "form": text["form"], "notes": [], "questions": questions[index]}
        for index, text in enumerate(texts)
        if index in questions
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("texts", type=Path, help="a memory.study_texts jsonl")
    parser.add_argument("--backend", choices=tuple(BACKENDS), default="openrouter")
    parser.add_argument("--limit", type=int, default=0, help="texts to take from the start; 0: all")
    parser.add_argument("--questions", type=int, default=4, help="questions asked about each text")
    parser.add_argument("--max-tokens", type=int, default=200, help="an answer cut here is dropped")
    parser.add_argument("--workers", type=int, default=32, help="calls in flight at once")
    parser.add_argument("--chunk", type=int, default=256, help="texts whose episodes are written together")
    parser.add_argument(
        "--window-words", type=int, default=0, help="study a text window by window of this many words; 0: whole"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    texts = [json.loads(line) for line in args.texts.read_text().splitlines()]
    texts = texts[: args.limit] if args.limit else texts
    client = Client(BACKENDS[args.backend])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    started, episodes, questions = time.monotonic(), 0, 0
    with ThreadPoolExecutor(args.workers) as pool, args.out.open("w") as file:
        for start in range(0, len(texts), args.chunk):
            for episode in study_episodes(client, pool, texts[start : start + args.chunk], args):
                file.write(json.dumps(episode) + "\n")
                episodes, questions = episodes + 1, questions + len(episode["questions"])
            file.flush()
            minutes = (time.monotonic() - started) / 60
            logger.info(
                f"{min(start + args.chunk, len(texts))} of {len(texts)} texts: {episodes} episodes, {questions} "
                f"answered questions, {minutes:.1f} min, {dict(client.usage)}"
            )


if __name__ == "__main__":
    main()
