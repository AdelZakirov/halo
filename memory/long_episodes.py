"""Long episodes joined from short ones: the sessions of text episodes (memory.text_facts) one after another, a blank
line apart, up to a word budget drawn per episode, every note's spans moved to where its text now stands and every
fact renamed to its piece. Each episode asks some of its pieces' questions, and an answerable question records where in
the long session its answer stands (`position`, 0 at the start and 1 at the end), so a reply can be scored by place.
windows() splits a long text the same way back, for generators that ask about it window by window, and piece_spans()
cuts one into the pieces a memory writes one after another. One JSON line per episode:
    python -m memory.long_episodes data/datasets/memory_domains/train-facts-minimax-flash.jsonl --words 4000,16000 \\
        --episodes 2000 --out data/datasets/memory_long/haystack-train.jsonl
"""

import argparse
import json
import random
import re
from pathlib import Path

JOINER = "\n\n"
SENTENCE_END = re.compile(r"[.!?][\"')\]]*$")


def windows(text: str, words: int) -> list[str]:
    """The text's paragraphs (split at JOINER) grouped in order into windows of at most `words` words, a longer
    paragraph standing alone; joined by JOINER they give the text back."""
    groups, size = [], 0
    for paragraph in text.split(JOINER):
        count = len(paragraph.split())
        if groups and size + count <= words:
            groups[-1].append(paragraph)
            size += count
        else:
            groups.append([paragraph])
            size = count
    return [JOINER.join(group) for group in groups]


def piece_spans(text: str, words: int, avoid: list[tuple[int, int]] = ()) -> list[tuple[int, int]]:
    """(start, end) of the text's pieces in order, each of at most `words` words, the whitespace between two pieces in
    neither; the first starts at 0 and the last ends at len(text). A piece ends at its last paragraph break, else its
    last sentence end, else its last word, of those at least a quarter of `words` in; never between two words that a
    span of `avoid` holds, so a piece can pass `words` when such a span does."""
    found = list(re.finditer(r"\S+", text))
    allowed = [
        w for w in range(len(found) - 1)
        if not any(a < found[w].end() and b > found[w + 1].start() for a, b in avoid)
    ]  # fmt: skip  # the words a piece may end at

    def kind(w: int) -> int:
        if JOINER in text[found[w].end() : found[w + 1].start()]:
            return 2
        return 1 if SENTENCE_END.search(found[w].group()) else 0

    cuts, start = [], 0  # cuts: the index of each piece's last word
    while len(found) - start > words:
        later = [w for w in allowed if w >= start]
        if not later:
            break
        inside = [w for w in later if w < start + words] or later[:1]
        late = [w for w in inside if w - start + 1 >= words // 4] or inside
        cut = max(late, key=lambda w: (kind(w), w))
        cuts.append(cut)
        start = cut + 1
    starts = [0] + [found[cut + 1].start() for cut in cuts]
    ends = [found[cut].end() for cut in cuts] + [len(text)]
    return list(zip(starts, ends, strict=True))


def join_episodes(pieces: list[dict]) -> dict:
    """One episode whose session is the pieces' sessions joined by JOINER, with all their notes and questions; piece
    k's facts are renamed p{k}.{attribute}, so that no two pieces share one, and every answerable question gets its
    answer's `position`."""
    sessions, notes, questions, offset = [], [], [], 0
    for index, piece in enumerate(pieces):
        sessions.append(piece["session"])
        renamed = {}
        for note in piece["notes"]:
            renamed[note["attribute"]] = f"p{index}.{note['attribute']}"
            moved = dict(note, attribute=renamed[note["attribute"]])
            for name in ("span", "value_span"):
                if note.get(name) is not None:
                    moved[name] = [at + offset for at in note[name]]
            notes.append(moved)
        for question in piece["questions"]:
            questions.append(
                dict(question, attribute=renamed.get(question["attribute"], f"p{index}.{question['attribute']}"))
            )
        offset += len(piece["session"]) + len(JOINER)
    session = JOINER.join(sessions)
    starts = {note["attribute"]: note["value_span"][0] for note in notes if note.get("value_span") is not None}
    for question in questions:
        if question["attribute"] in starts and question["kind"] != "absent_attribute":
            question["position"] = round(starts[question["attribute"]] / len(session), 4)
    return {"session": session, "form": "haystack", "notes": notes, "questions": questions}


def build_long_episode(rng: random.Random, pool: list[dict], words: int, answerable: int, absent: int) -> dict:
    """A joined episode of distinct pieces drawn from `pool` until their words reach `words` (the last piece may pass
    it, and a pool too small ends it short), asking
    `answerable` of their answerable questions and `absent` of their unanswerable ones, drawn at random."""
    pieces, total = [], 0
    for index in rng.sample(range(len(pool)), len(pool)):
        if total >= words:
            break
        pieces.append(pool[index])
        total += len(pool[index]["session"].split())
    return ask_some(rng, join_episodes(pieces), answerable, absent)


def ask_some(rng: random.Random, episode: dict, answerable: int, absent: int) -> dict:
    """The episode asking `answerable` of its answerable questions and `absent` of its unanswerable ones, drawn at
    random and kept in their order."""
    known = [question for question in episode["questions"] if question["kind"] != "absent_attribute"]
    unknown = [question for question in episode["questions"] if question["kind"] == "absent_attribute"]
    asked = rng.sample(known, min(answerable, len(known))) + rng.sample(unknown, min(absent, len(unknown)))
    return episode | {"questions": sorted(asked, key=episode["questions"].index)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("records", type=Path, nargs="+", help="memory.text_facts jsonl files")
    parser.add_argument("--words", help="comma-separated word budgets, one drawn per joined episode")
    parser.add_argument("--episodes", type=int, help="joined episodes to write")
    parser.add_argument(
        "--alone", action="store_true", help="keep each record as its own episode, only drawing its questions"
    )
    parser.add_argument("--answerable", type=int, default=10, help="answerable questions asked per episode")
    parser.add_argument("--absent", type=int, default=2, help="unanswerable questions asked per episode")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    pool = [json.loads(line) for path in args.records for line in path.read_text().splitlines() if line.strip()]
    if args.alone:
        episodes = [ask_some(rng, record, args.answerable, args.absent) for record in pool]
    elif args.words and args.episodes:
        budgets = [int(words) for words in args.words.split(",")]
        episodes = [
            build_long_episode(rng, pool, rng.choice(budgets), args.answerable, args.absent)
            for _ in range(args.episodes)
        ]
    else:
        raise ValueError("give --words and --episodes to join records, or --alone to keep each one")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(episode) + "\n" for episode in episodes))


if __name__ == "__main__":
    main()
