"""Memory episodes whose first session is a real text (a memory.domain_texts or memory.study_texts file) and whose
questions have short answers copied from it word for word, plus questions about details the text never gives (answer
unknown). A model behind an API (memory.hosted) writes both; an answer is kept only where it stands in the text after
a space, so each one is also a note that stores a value, read back by the write checks. With --window-words a long
text is asked about window by window, its paragraphs grouped up to that many words, so the questions cover all of it.
With --style key the questions ask only for the facts most worth remembering, one fact each, about one per
--words-per-question words of the text, so a memory trained on them learns what of a text to keep:
    python -m memory.text_facts data/datasets/memory_domains/texts-train.jsonl \\
        --out data/datasets/memory_domains/train-facts.jsonl
"""

import argparse
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from memory.hosted import BACKENDS, Client
from memory.long_episodes import join_episodes, windows
from memory.people import UNKNOWN
from memory.profiles import parse_json

logger = logging.getLogger(__name__)

TEXT_SUBJECT = "text"  # the person field of a text episode's notes and questions
MAX_ANSWER_WORDS = 40
ASK = """Read the text below. Then write:
- {answerable} questions whose answers are spans copied from the text character for character, of mixed lengths: \
about a third short (1 to 3 words: a name, number, date, amount, term or place), a third medium (4 to 12 words: a \
phrase, a title, a step) and a third long (13 to {max_words} words: a whole clause or sentence, such as a definition, \
a claim, a reason, an instruction or a line of code, without its final full stop). Ask about different details, \
spread over the whole text; a short text may have fewer.
- {unanswerable} questions about details that a reader might expect but that the text does not give; their answer is \
unknown.
Each question must make sense on its own, to someone who read the text days ago and no longer has it: name what it is \
about instead of saying "the text", "the passage" or "the author".
Answer with a JSON object {{"answerable": [{{"question": "...", "answer": "..."}}, ...], "unanswerable": ["...", ...]}} \
and nothing else.

{text}"""
KEY_ASK = """Read the text below. Pick the facts in it most worth remembering: what someone who read it would need to \
recall days later, such as who and what it is about, decisions, outcomes, key names, dates, amounts and rules. Skip \
incidental details. Then write:
- at most {answerable} questions, one fact each, whose answers are spans copied from the text character for \
character, 1 to 12 words long (a name, number, date, amount, term, place or short phrase). Order them from the most \
important; fewer is fine if the text holds fewer facts worth remembering.
- {unanswerable} questions about details that a reader might expect but that the text does not give; their answer is \
unknown.
Each question must make sense on its own, to someone who read the text days ago and no longer has it: name what it is \
about instead of saying "the text", "the passage" or "the author".
Answer with a JSON object {{"answerable": [{{"question": "...", "answer": "..."}}, ...], "unanswerable": ["...", ...]}} \
and nothing else.

{text}"""


def find_value(text: str, answer: str) -> int | None:
    """Where the answer first stands in the text after a space and before no letter or digit, None if nowhere."""
    start = text.find(answer)
    while start != -1:
        end = start + len(answer)
        if start > 0 and text[start - 1] == " " and (end == len(text) or not text[end].isalnum()):
            return start
        start = text.find(answer, start + 1)
    return None


def text_episode(text: str, form: str, reply: dict | None) -> dict | None:
    """The episode of a text from a model's reply: a note and a question of kind once for each answer that stands in
    the text (first occurrence), and a question of kind absent_attribute for each unanswerable one; None when no
    answer stands in the text. Questions asked twice keep the first."""
    if not isinstance(reply, dict):
        return None
    notes, questions, asked = [], [], set()
    for item in reply.get("answerable") or []:
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("question"), str)
            or not isinstance(item.get("answer"), str)
        ):
            continue
        question, answer = item["question"].strip(), item["answer"].strip().rstrip(".")
        if not question.endswith("?") or question in asked or not answer or answer.lower() == UNKNOWN:
            continue
        start = find_value(text, answer) if len(answer.split()) <= MAX_ANSWER_WORDS else None
        if start is None:
            continue
        asked.add(question)
        attribute = f"q{len(questions)}"
        notes.append({
            "kind": "state", "person": TEXT_SUBJECT, "attribute": attribute, "value": answer,
            "span": [start, start + len(answer)], "value_span": [start, start + len(answer)],
        })  # fmt: skip
        questions.append(
            {"text": question, "answer": answer, "kind": "once", "person": TEXT_SUBJECT, "attribute": attribute}
        )
    if not questions:
        return None
    for question in reply.get("unanswerable") or []:
        if isinstance(question, str) and question.strip().endswith("?") and question.strip() not in asked:
            asked.add(question.strip())
            attribute = f"q{len(questions)}"
            questions.append({
                "text": question.strip(), "answer": UNKNOWN, "kind": "absent_attribute", "person": TEXT_SUBJECT,
                "attribute": attribute,
            })  # fmt: skip
    return {"session": text, "form": form, "notes": notes, "questions": questions}


def windowed_episode(text: str, form: str, parts: list[str], replies: list[dict | None]) -> dict | None:
    """The episode of a text asked about window by window (`parts`, from windows(), and each one's reply): every
    window's facts, moved to where the window stands and renamed to it; None when no answer stands in any window."""
    pieces = [
        text_episode(part, form, reply) or {"session": part, "notes": [], "questions": []}
        for part, reply in zip(parts, replies, strict=True)
    ]
    if not any(piece["questions"] for piece in pieces):
        return None
    episode = join_episodes(pieces)
    if episode["session"] != text:
        raise ValueError("the windows do not join back into their text: split it with windows()")
    return episode | {"form": form}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("texts", type=Path, help='a jsonl of {"text", "form"}')
    parser.add_argument("--backend", choices=tuple(BACKENDS), default="terra")
    parser.add_argument("--style", choices=("details", "key"), default="details", help="ASK or KEY_ASK")
    parser.add_argument("--answerable", type=int, default=6, help="questions per text; with --style key the most")
    parser.add_argument(
        "--words-per-question", type=int, default=150, help="with --style key, a text's words per question asked"
    )
    parser.add_argument("--unanswerable", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0, help="texts to take from the start; 0: all")
    parser.add_argument("--workers", type=int, default=32, help="calls in flight at once")
    parser.add_argument("--chunk", type=int, default=256, help="texts whose episodes are written together")
    parser.add_argument(
        "--window-words", type=int, default=0, help="ask about a text window by window of this many words; 0: whole"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    texts = [json.loads(line) for line in args.texts.read_text().splitlines()]
    texts = texts[: args.limit] if args.limit else texts
    client = Client(BACKENDS[args.backend])
    ask = {"answerable": args.answerable, "unanswerable": args.unanswerable, "max_words": MAX_ANSWER_WORDS}

    def prompt(text: str) -> str:
        if args.style == "details":
            return ASK.format(text=text, **ask)
        count = min(args.answerable, max(2, len(text.split()) // args.words_per_question))
        return KEY_ASK.format(text=text, answerable=count, unanswerable=args.unanswerable)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    started, episodes, questions = time.monotonic(), 0, 0
    with ThreadPoolExecutor(args.workers) as pool, args.out.open("w") as file:
        for start in range(0, len(texts), args.chunk):
            chunk = texts[start : start + args.chunk]
            parts = [
                windows(text["text"], args.window_words) if args.window_words else [text["text"]] for text in chunk
            ]
            replies = iter(pool.map(lambda part: client.reply(prompt(part), 8000), sum(parts, [])))
            for text, split in zip(chunk, parts, strict=True):
                answered = [parse_json(next(replies)) for _ in split]
                episode = windowed_episode(text["text"], text["form"], split, answered)
                if episode is not None:
                    file.write(json.dumps(episode) + "\n")
                    episodes, questions = episodes + 1, questions + len(episode["questions"])
            file.flush()
            logger.info(
                f"{min(start + args.chunk, len(texts))} of {len(texts)} texts: {episodes} episodes, {questions} "
                f"questions, {(time.monotonic() - started) / 60:.1f} min, {dict(client.usage)}"
            )


if __name__ == "__main__":
    main()
