"""Memory episodes shaped like a real chat: a user tells an assistant about themselves and the people around them in
the first person, in their own style, with the assistant's replies, now and then correcting or taking back what they
said; later questions ask, in a new conversation, what the user said ("What's my dog's name?", "Where does Marta's
brother live?", "Remind me when my flight is"), each fact once, with questions about what was never said (answer
unknown). A model behind an API (memory.hosted) writes each conversation from a drawn persona outline, then reads it
back and answers the questions; a question stays only when that reading settles its answer. The first
session is the conversation as memory.talk writes it, in one of its forms (--forms, drawn per episode): `chat`, User:
and Assistant: turns; `user`, the User: turns alone; `notes`, the user's messages as lines. A value that stands in the
session after a space is also a note that stores it, read back by the write checks:
    python -m memory.persona_chats --episodes 4000 --split train --backend gpt4o \\
        --out data/datasets/memory_persona/train-persona.jsonl
"""

import argparse
import json
import logging
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from memory.consistency import READ, numbered, parse_numbered
from memory.hosted import BACKENDS, Client
from memory.people import UNKNOWN, names_of
from memory.profiles import parse_json
from memory.scoring import settles
from memory.text_facts import find_value

logger = logging.getLogger(__name__)

FORMS = ("chat", "user", "notes")
FORM_WEIGHTS = (0.6, 0.15, 0.25)
TOPICS = (
    "their job and employer", "the city they live in", "where they grew up", "their age or birthday",
    "a pet's name and kind", "their partner's name and job", "a sibling's name and where they live",
    "a child's name and age", "their car", "a hobby", "a sport they play or train for", "a favourite food or dish",
    "a food allergy", "an upcoming trip: destination and date", "a work project: its name and deadline",
    "a budget or price they mentioned", "a doctor or dentist appointment: day and time", "a language they are learning",
    "a book they are reading", "a band or musician they love", "their school or university and subject",
    "a friend's name, city and job", "a coworker's name and role", "a parent's birthday or plan",
    "their phone or laptop model", "a restaurant they booked: name and time", "their gym or running club",
    "a plant or garden plan", "a house move: from where to where, when", "their team at work and who does what",
)  # fmt: skip
STYLES = (
    "casual, lowercase, a few typos", "chatty and rambling, long messages", "short and terse",
    "friendly with an emoji now and then", "polite and fairly formal", "excited, lots of exclamation marks",
    "non-native English, simple sentences", "dry and matter-of-fact",
)  # fmt: skip
ASK = """Write a realistic chat between a user and an AI assistant, as JSON only (no prose, no code fence).

The user: {who}. Their writing style: {style}.
In {turns} user messages the user mentions, naturally and spread over the chat, facts about: {topics}. Some facts are \
about themselves, some about people in their life (give those people names). {changes}{retraction}One user message \
is an ordinary request unrelated to the facts (a recommendation, a recipe, an explanation). The assistant replies as \
a warm, helpful chat model: 1 to 4 sentences, often a follow-up question, never a list of the user's facts.

Then write one question per fact that a later, separate conversation might ask the assistant, from the user's side: \
mix the forms "What's my ...?", "Where does my sister ...?", "Remind me ...", "Do you remember ...?"{named}. Also \
write {absent} questions in the same voice about things the user never said (a missing detail of a person they \
mentioned, or a fact of the same kind they never gave), whose answer is "unknown".

Every answer is short (1 to 6 words), names exactly what its question asks for (a "who" question gets a name, a \
"when" question a date or time) and is copied character for character from a user message; for a fact the user \
changed, the answer is the newest value, and the question asks about that fact; for a fact the user took back, the \
answer is "unknown".

JSON shape:
{{"turns": [{{"user": "...", "assistant": "..."}}],
 "facts": [{{"person": "the user's own name, or 'user', or the other person's name", "attribute": "a short label", \
"value": "exact span from a user message, or null if taken back", "kind": "state | change | retraction"}}],
 "questions": [{{"text": "...", "answer": "... or unknown", "person": "as in facts", "attribute": "as in facts", \
"kind": "once | overwritten | retracted | absent_attribute"}}]}}
A change gives two facts, kind state with the old value then kind change with the new one; a retraction gives the \
fact as stated (state) then kind retraction with value null."""


def _outline(rng: random.Random, names: list[str]) -> dict:
    """A drawn persona: who the user is, how they write, what they talk about, what they change or take back."""
    name = rng.choice(names) if rng.random() < 0.8 else None
    changes = rng.choice((0, 1, 1, 2))
    return {
        "name": name,
        "who": f"{name}, who says their name early in the chat" if name else "someone who never says their name",
        "style": rng.choice(STYLES),
        "turns": rng.randint(4, 8),
        "topics": "; ".join(rng.sample(TOPICS, rng.randint(5, 9))),
        "changes": (
            f"In {changes} later message{'s' if changes > 1 else ''} the user corrects or updates a fact they gave "
            "earlier (a move, a new date, a changed plan). "
            if changes
            else ""
        ),
        "retraction": "Once the user takes a fact back without giving a new value. " if rng.random() < 0.3 else "",
        "named": (
            f", and, for some, the user's name in the third person (\"Where does {name.split()[0]}'s brother live?\")"
            if name
            else ""
        ),
        "absent": rng.randint(2, 3),
    }


def _session(turns: list[dict], form: str) -> str:
    """The first session as memory.talk writes a day in `form`."""
    if form == "chat":
        return "\n\n".join(f"User: {turn['user']}\n\nAssistant: {turn['assistant']}" for turn in turns)
    if form == "user":
        return "\n\n".join(f"User: {turn['user']}" for turn in turns)
    return "\n".join(turn["user"] for turn in turns)


def persona_episode(reply: dict | None, form: str) -> dict | None:
    """The episode of a model's reply: the session in `form`, a note for each fact (with its value's span where the
    value stands in the session after a space) and the questions whose answers stand in a user message or are
    unknown; None for a reply without turns or questions."""
    if not reply or not isinstance(reply.get("turns"), list) or not isinstance(reply.get("questions"), list):
        return None
    turns = [turn for turn in reply["turns"] if isinstance(turn, dict) and turn.get("user") and turn.get("assistant")]
    if len(turns) < 3:
        return None
    session = _session(turns, form)
    said = "\n".join(turn["user"] for turn in turns)
    notes = []
    for fact in reply.get("facts") or []:
        if not isinstance(fact, dict) or not fact.get("attribute") or fact.get("kind") not in ("state", "change",
                                                                                            "retraction"):  # fmt: skip
            continue
        value = fact.get("value") if fact["kind"] != "retraction" else None
        note = {"kind": fact["kind"], "person": str(fact.get("person") or "user"), "attribute": str(fact["attribute"]),
                "value": value}  # fmt: skip
        start = find_value(session, value) if isinstance(value, str) and value else None
        note["span"] = [start, start + len(value)] if start is not None else [0, 0]
        if start is not None:
            note["value_span"] = note["span"]
        notes.append(note)
    questions = []
    for question in reply["questions"]:
        if not isinstance(question, dict) or not question.get("text") or not isinstance(question.get("answer"), str):
            continue
        answer = question["answer"].strip()
        unknown = answer.lower() in (UNKNOWN, "unknown.")
        if not unknown and (len(answer.split()) > 6 or answer not in said):
            continue
        kind = question.get("kind") if question.get("kind") in ("once", "overwritten", "retracted") else "once"
        questions.append({"text": question["text"].strip(), "answer": UNKNOWN if unknown else answer,
                          "kind": ("absent_attribute" if kind == "once" else kind) if unknown else kind,
                          "person": str(question.get("person") or "user"),
                          "attribute": str(question.get("attribute") or "")})  # fmt: skip
    if len(questions) < 3:
        return None
    return {"session": session, "form": f"persona-{form}", "notes": notes, "questions": questions}


def check(episode: dict, reader: Client) -> dict | None:
    """The episode with the questions a reader of its session answers as written (an unknown one: the reader says
    unknown), None when fewer than three are left or no answerable one."""
    texts = [question["text"] for question in episode["questions"]]
    reply = reader.reply(READ.format(text=episode["session"], questions=numbered(texts)), 800)
    kept = [
        question
        for question, answer in zip(episode["questions"], parse_numbered(reply, len(texts)), strict=True)
        if answer is not None
        and (
            answer.strip(" .").lower() == UNKNOWN
            if question["answer"] == UNKNOWN
            else settles(answer, question["answer"])
        )
    ]
    if len(kept) < 3 or all(question["answer"] == UNKNOWN for question in kept):
        return None
    return episode | {"questions": kept}


def _build(client: Client, prompt: str, form: str) -> dict | None:
    episode = persona_episode(parse_json(client.reply(prompt, 3000, temperature=1.0)), form)
    return check(episode, client) if episode is not None else None


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--split", choices=("train", "eval"), default="train", help="which people's names to draw")
    parser.add_argument("--backend", choices=tuple(BACKENDS), default="gpt4o")
    parser.add_argument("--forms", nargs="+", choices=FORMS, default=list(FORMS))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=16, help="calls in flight at once")
    parser.add_argument("--chunk", type=int, default=128, help="episodes written together")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    names = names_of(args.split)
    weights = [FORM_WEIGHTS[FORMS.index(form)] for form in args.forms]
    outlines = [_outline(rng, names) for _ in range(args.episodes)]
    forms = rng.choices(args.forms, weights, k=args.episodes)
    client = Client(BACKENDS[args.backend])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    started, kept, questions = time.monotonic(), 0, 0
    with ThreadPoolExecutor(args.workers) as pool, args.out.open("w") as file:
        for start in range(0, args.episodes, args.chunk):
            chunk = outlines[start : start + args.chunk]
            prompts = [ASK.format(**{key: value for key, value in o.items() if key != "name"}) for o in chunk]
            jobs = zip(prompts, forms[start : start + args.chunk], strict=True)
            built = pool.map(lambda job: _build(client, *job), jobs)
            for episode in built:
                if episode is not None:
                    file.write(json.dumps(episode) + "\n")
                    kept, questions = kept + 1, questions + len(episode["questions"])
            file.flush()
            logger.info(
                f"{min(start + args.chunk, args.episodes)} of {args.episodes} outlines: {kept} episodes, {questions} "
                f"questions, {(time.monotonic() - started) / 60:.1f} min, {dict(client.usage)}"
            )


if __name__ == "__main__":
    main()
