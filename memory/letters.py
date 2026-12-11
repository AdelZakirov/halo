"""Short personal messages with questions about their details, written by an OpenAI model, as passages for
memory.passages: each message is one paragraph that never names its writer, and each question names the writer as
{name} and has an answer copied from the message. A message or question that breaks a rule is dropped, and the token
use is printed. Needs OPENAI_API_KEY:
    python -m memory.letters --calls 34 --out data/raw/memory_letters/eval.jsonl
"""

import argparse
import json
import logging
import os
import random
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from memory.passages import PROSE, bucket_of

logger = logging.getLogger(__name__)

MODEL = "gpt-6-luna"
API = "https://api.openai.com/v1/chat/completions"
WORDS = (14, 17, 12, 26, 32, 38, 45, 55, 65, 75, 90, 100)  # one message of each length per call
QUESTIONS = 2  # per message
THEMES = (
    "a move to a new flat", "a sister's wedding", "a broken car", "a new job", "a dog that ran away", "a garden",
    "a trip by train", "a birthday party", "a leaking roof", "a cooking class", "a football club", "a new neighbour",
    "a hospital visit", "a lost wallet", "a school reunion", "a camping weekend", "a bakery that closed",
    "a concert", "a bicycle repair", "a cousin's baby", "a job interview", "a holiday by the sea", "a chess club",
    "a flooded basement", "a painting course", "a market stall", "a house sale", "a marathon", "a new cat",
    "a library book", "a family dinner", "a flight delay", "a choir", "a fishing trip", "a power cut", "a dentist",
)  # fmt: skip
SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["messages"],
    "properties": {
        "messages": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["text", "questions"],
                "properties": {
                    "text": {"type": "string"},
                    "questions": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["question", "answer"],
                            "properties": {"question": {"type": "string"}, "answer": {"type": "string"}},
                        },
                    },
                },
            },
        }
    },
}
INSTRUCTIONS = """Write short personal messages, each sent by one person to a friend. Return JSON matching the schema.
Rules for every message:
- One paragraph of plain prose, in the first person, that never names its writer.
- Everyday news with concrete details: names of people, pets, streets, shops and places, numbers, times, dates and
  prices. Use made-up, unusual names, not famous ones, and different details in every message.
- Only ASCII letters, digits, spaces and the punctuation , . ; : ! ? ' ( ) - / and no double quotes, lists or line
  breaks. Write the length in words you are given, within a few words.
- Then write {questions} questions about details of the message, as someone else would ask about its writer, with
  {{name}} standing for the writer, for example: Which street did {{name}}'s sister move to? Each answer is one to
  four words copied exactly from the message, with the same letters and case."""


def request(themes: list[str], key: str) -> tuple[list[dict], dict]:
    """One call's messages, one per WORDS length on the given themes, and the call's token usage."""
    asks = "\n".join(
        f"{i + 1}. {words} words, about {theme}" for i, (words, theme) in enumerate(zip(WORDS, themes, strict=True))
    )
    body = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": INSTRUCTIONS.format(questions=QUESTIONS)},
            {"role": "user", "content": f"Write {len(WORDS)} messages:\n{asks}"},
        ],
        "response_format": {"type": "json_schema", "json_schema": {"name": "letters", "strict": True,
                                                                   "schema": SCHEMA}},
    }  # fmt: skip
    call = urllib.request.Request(
        API, json.dumps(body).encode(), {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    )
    with urllib.request.urlopen(call, timeout=600) as response:
        reply = json.load(response)
    return json.loads(reply["choices"][0]["message"]["content"])["messages"], reply["usage"]


def valid(message: dict) -> dict | None:
    """The message with only its questions that name the writer and whose answer of one to four words stands in the
    text, or None when the text breaks a rule or no question is left."""
    text = " ".join(message["text"].split())
    if not PROSE.fullmatch(text) or bucket_of(len(text.split())) is None:
        return None
    questions = [
        q for q in message["questions"] if "{name}" in q["question"] and 1 <= len(q["answer"].split()) <= 4
        and " " + q["answer"] in " " + text
    ]  # fmt: skip
    return {"text": text, "questions": questions} if questions else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--calls", type=int, required=True, help=f"each asks for {len(WORDS)} messages")
    parser.add_argument("--seed", type=int, default=0, help="draws each call's themes")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    key = os.environ["OPENAI_API_KEY"]
    rng = random.Random(args.seed)
    themes = [rng.sample(THEMES, len(WORDS)) for _ in range(args.calls)]
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda drawn: request(drawn, key), themes))
    kept = [letter for messages, _ in results for message in messages if (letter := valid(message))]
    usage = {name: sum(u[name] for _, u in results) for name in ("prompt_tokens", "completion_tokens")}
    logger.info(f"{len(kept)} of {sum(len(m) for m, _ in results)} messages kept; {usage}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(letter) + "\n" for letter in kept))


if __name__ == "__main__":
    main()
