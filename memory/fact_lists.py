"""Fact-list episodes: for each text of a memory_checked file, Inkling-2-Mini writes down every fact of the text as short
notes, one a line, without seeing the questions; the notes are the episode's first session in place of the text, and
the text's own questions stay. A question whose answer the notes do not hold is dropped and counted (the notes alone
then cannot answer it); one that the notes hold word for word keeps a note with the answer's place for the write check.
--style picks the notes: every fact a line, every fact grouped a line per subject, or the important facts alone.
Mini runs behind an API (memory.hosted), greedy and without reasoning:
    python -m memory.fact_lists data/datasets/memory_checked/train-written-facts.jsonl --count 100 \\
        --out data/datasets/memory_facts/probe-written.jsonl
"""

import argparse
import json
import logging
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from memory.hosted import BACKENDS, Client
from memory.scoring import recall
from memory.self_study import LIST_MARK

logger = logging.getLogger(__name__)

COPY = "Copy names, numbers, dates, codes, versions and commands exactly as the text writes them. "
ONLY_NOTES = "Write only the notes: no numbering, no headings, nothing else.\n\n{text}"
ASKS = {
    # One fact a line, each naming its subject.
    "all": "Read the text below and write down every fact in it as short notes, one note per line. Each note must "
    "stand on its own: name in full what it is about (no pronouns, no 'it', 'they' or 'the company'), then give the "
    "fact. " + COPY + "Cover every fact, small details included. " + ONLY_NOTES,
    # Every fact, one line a subject: the subject once, then its facts.
    "grouped": "Read the text below and write down every fact in it as compact notes: one line per person, thing or "
    "event, which names it in full once and then gives all its facts, separated by semicolons, in as few words as "
    "possible. " + COPY + "Cover every fact, small details included, but drop filler words. " + ONLY_NOTES,
    # Only what matters, briefly.
    "key": "Read the text below and write down only its most important facts, the ones worth remembering later, as "
    "short notes, one note per line, and leave out minor or obvious details. Each note must stand on its own: name in "
    "full what it is about (no pronouns), then give the fact in as few words as possible. " + COPY + ONLY_NOTES,
}
FACT_TOKENS = 8192  # a list cut here is dropped
HELD_RECALL = 0.8  # the share of an answer's words one note must hold for the notes to hold the answer


def parse_facts(reply: str) -> list[str]:
    """The reply's non-empty lines, their list marks removed, each once."""
    facts = []
    for line in reply.splitlines():
        fact = LIST_MARK.sub("", line).strip()
        if fact and fact not in facts:
            facts.append(fact)
    return facts


def find_value(session: str, value: str) -> int | None:
    """Where the value first stands in the session after a space, ignoring case, or None."""
    lowered, wanted = session.lower(), " " + value.lower()
    at = lowered.find(wanted)
    return None if at < 0 or len(lowered) != len(session) else at + 1


def fact_episode(record: dict, facts: list[str]) -> tuple[dict, Counter]:
    """The episode of the record's notes, and the count of its answerable questions held word for word (`exact`),
    held by one note (`held`) and dropped."""
    session = "\n".join(facts)
    tally, questions, notes = Counter(), [], []
    for question in record["questions"]:
        if question["kind"] != "once":
            questions.append(question)
            continue
        tally["answerable"] += 1
        at = find_value(session, question["answer"])
        held = at is not None or any(recall(fact, question["answer"]) >= HELD_RECALL for fact in facts)
        if not held:
            tally["dropped"] += 1
            continue
        tally["held"] += 1
        questions.append(question)
        if at is not None:
            tally["exact"] += 1
            span = [at, at + len(question["answer"])]
            notes.append({"kind": "state", "person": question["person"], "attribute": question["attribute"],
                          "value": session[span[0] : span[1]], "span": span, "value_span": span})  # fmt: skip
        else:
            notes.append({"kind": "state", "person": question["person"], "attribute": question["attribute"],
                          "value": question["answer"], "span": None, "value_span": None})  # fmt: skip
    episode = {"session": session, "text": record["session"], "notes": notes, "questions": questions}
    if "form" in record:
        episode["form"] = record["form"]
    return episode, tally


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("records", type=Path, help="a memory_checked jsonl of texts with their questions")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, help="the records from --start to list; all when unset")
    parser.add_argument("--style", choices=sorted(ASKS), default="all", help="what Mini is asked to write down")
    parser.add_argument("--backend", choices=sorted(BACKENDS), default="openrouter")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    lines = args.records.read_text().splitlines()[args.start :]
    records = [json.loads(line) for line in lines[: args.count]]
    client = Client(BACKENDS[args.backend], timeout=300)
    with ThreadPoolExecutor(args.workers) as pool:
        replies = list(
            pool.map(
                lambda record: client.reply(ASKS[args.style].format(text=record["session"]), FACT_TOKENS), records
            )
        )
    tally, episodes = Counter(), []
    for record, reply in zip(records, replies, strict=True):
        if reply is None:
            tally["no_reply"] += 1
            continue
        facts = parse_facts(reply)
        episode, counts = fact_episode(record, facts)
        tally.update(counts)
        tally["facts"] += len(facts)
        tally["text_words"] += len(record["session"].split())
        tally["fact_words"] += len(episode["session"].split())
        if any(question["kind"] == "once" for question in episode["questions"]):
            episodes.append(episode)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(episode) + "\n" for episode in episodes))
    logger.info(f"{len(episodes)} episodes of {len(records)} texts, {dict(tally)}, usage {dict(client.usage)}")


if __name__ == "__main__":
    main()
