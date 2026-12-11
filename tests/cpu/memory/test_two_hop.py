"""Two-hop episodes: every two-step answer is the city the notes state, once and unchanged, for the manager they name,
and each manager note stores the manager's name where the text has it."""

import random

from memory.two_hop import two_hop_episode


def test_two_hop_answers_follow_the_manager_notes():
    for seed in range(20):
        record = two_hop_episode(random.Random(seed), 16, 4, "eval").record()
        notes, session = record["notes"], record["session"]
        manager_of = {note["person"]: note["value"] for note in notes if note["attribute"] == "manager"}
        for note in notes:
            if note["attribute"] == "manager":
                start, end = note["value_span"]
                assert session[start:end] == note["value"]
        cities = {}
        for note in notes:
            if note["attribute"] == "city":
                cities.setdefault(note["person"], []).append(note)
        by_kind = {}
        for question in record["questions"]:
            by_kind.setdefault(question["kind"], []).append(question)
        assert len(by_kind["two_hop"]) == len(by_kind["relation"]) == len(by_kind["once"]) == len(manager_of)
        for question in by_kind["two_hop"]:
            stated = cities[manager_of[question["person"]]]
            assert [note["kind"] for note in stated] == ["state"]
            assert question["answer"] == stated[0]["value"]
        assert {q["answer"] for q in by_kind["relation"]} == set(manager_of.values())
