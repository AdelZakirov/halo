"""Episodes of questions in two steps, to test whether the loop helps a memory compose facts: a memory.people episode
gains notes that name a person's manager ("Ines Holm reports to Pavel Varga."), and its questions become, for each
such pair, the manager's city asked through the person ("Which city does Ines Holm's manager live in?", kind
`two_hop`) and the two steps alone: the manager (`relation`) and the manager's city (`once`). Only a city stated once
and never changed is asked about, so each answer is the one the notes leave. One JSON line per episode:
    python -m memory.two_hop --episodes 100 --pairs 4 --out data/datasets/memory_people/eval-two-hop.jsonl
"""

import argparse
import json
import random
from pathlib import Path

from memory.people import ATTRIBUTES, Episode, Note, Question, build_episode, fill_template, names_of, split_of

RELATIONS = (
    "{name}'s manager is {value}.",
    "{name} reports to {value}.",
    "At work, {name} answers to {value}.",
    "The person {name} reports to is {value}.",
)
RELATION_QUESTIONS = ("Who is {name}'s manager?", "Who does {name} report to?")
TWO_HOP_QUESTIONS = (
    "Which city does {name}'s manager live in?",
    "Where does the manager of {name} live?",
    "In which city is {name}'s manager based?",
)


def two_hop_episode(rng: random.Random, facts: int, pairs: int, split: str) -> Episode:
    """A memory.people episode of `facts` facts with up to `pairs` manager notes added at random places, each naming
    as manager a person whose city it states once, and asking only about those pairs; the people they manage are new
    names of the split. An episode with no such city is drawn again."""
    cities = {}
    while not cities:  # an episode whose every stated city is changed or retracted has no manager to name
        episode = build_episode(rng, facts, split)
        edited = {(note.person, note.attribute) for note in episode.notes if note.kind in ("change", "retraction")}
        cities = {
            note.person: note.value
            for note in episode.notes
            if note.kind == "state" and note.attribute == "city" and (note.person, "city") not in edited
        }
    managers = rng.sample(sorted(cities), min(pairs, len(cities)))
    present = {note.person for note in episode.notes if note.person} | {q.person for q in episode.questions}
    staff = rng.sample([name for name in names_of(split) if name not in present], len(managers))
    notes, questions = list(episode.notes), []
    for person, manager in zip(staff, managers, strict=True):
        text, at = fill_template(rng.choice(RELATIONS), name=person, value=manager)
        notes.insert(rng.randint(0, len(notes)), Note(text, "state", person, "manager", manager, at))
        questions += [
            Question(rng.choice(TWO_HOP_QUESTIONS).format(name=person), cities[manager], "two_hop", person, "city"),
            Question(rng.choice(RELATION_QUESTIONS).format(name=person), manager, "relation", person, "manager"),
            Question(
                rng.choice(split_of(ATTRIBUTES["city"].questions, split)).format(name=manager),
                cities[manager],
                "once",
                manager,
                "city",
            ),
        ]
    rng.shuffle(questions)
    return Episode(tuple(notes), tuple(questions))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=("train", "eval"), default="eval")
    parser.add_argument("--facts", type=int, default=16)
    parser.add_argument("--pairs", type=int, default=4)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    episodes = [two_hop_episode(rng, args.facts, args.pairs, args.split).record() for _ in range(args.episodes)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(episode) + "\n" for episode in episodes))


if __name__ == "__main__":
    main()
