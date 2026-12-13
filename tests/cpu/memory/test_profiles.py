"""Profile episodes: a model's profile is kept only when every template keeps its placeholders and every value has the
tokens it has in an answer; every answer follows from replaying the notes; the notes never open with a value."""

import json
import random

import pytest

from memory.people import KINDS, UNKNOWN
from memory.profiles import (
    EVAL_EVERY,
    Attribute,
    Profile,
    build_episode,
    load_profiles,
    parse_json,
    profile_record,
    split_of_type,
    validate_attribute,
    validate_profile,
)


def _raw_attribute(noun: str) -> dict:
    return {
        "noun": noun,
        "values": ["2017", "1998", "red oak", "Blue Harbor", "42 kg", "v3.1"],
        "states": [
            "{entity} has {value} as its " + noun + ".",
            "The " + noun + " of {entity} is {value}.",
            "Only {value} is the " + noun + " of {entity}.",
            "{value} is recorded for {entity}.",
        ],
        "changes": ["The " + noun + " of {entity} went from {old} to {value}.", "Now {value} is it for {entity}."],
        "retractions": ["Nobody knows the " + noun + " of {entity} now.", "The {old} for {entity} was withdrawn."],
        "questions": ["What is the " + noun + " of {entity}?", "Which " + noun + " does {entity} have?", "{entity}?"],
    }


def _profiles(count: int, split: str = "train") -> list[Profile]:
    raws = [
        {
            "names": [f"Entity {index} {letter}" for letter in "ABC"],
            "attributes": [_raw_attribute(f"noun{a}") for a in range(5)],
        }
        for index in range(count)
    ]
    return [validate_profile(raw, "domain", "kind", split, 5, 3) for raw in raws]


def test_a_valid_attribute_is_kept_with_its_lists():
    attribute = validate_attribute(_raw_attribute("release year"))
    assert attribute is not None and attribute.values[0] == "2017" and len(attribute.states) == 4


@pytest.mark.parametrize(
    ("field", "broken"),
    [
        ("states", "{entity} was released in 2017."),  # a value written into the template
        ("states", "The release of {entity} is ({value})."),  # a value after no space
        ("states", "{entity} came out in {value}s."),  # a letter right after the value
        ("changes", "{entity} moved to {value} and {value}."),  # a placeholder twice
        ("retractions", "{entity} no longer has {value}."),  # a value in a retraction
        ("questions", "What is the {noun} of {entity}?"),  # a placeholder no question takes
    ],
)
def test_a_broken_template_drops_the_attribute(field, broken):
    raw = _raw_attribute("release year")
    raw[field][0] = broken
    assert validate_attribute(raw) is None


@pytest.mark.parametrize(
    "values",
    [
        ["2017", "2017", "1998", "red", "blue", "green"],  # a value twice
        ["2017", "unknown", "1998", "red", "blue", "green"],  # the answer to a retracted fact
        ["oak", "red oak", "1998", "2017", "blue", "green"],  # one inside another
        [" ".join(["word"] * 41), "1998", "2017", "red", "blue", "green"],  # past MAX_VALUE_WORDS,
    ],
)
def test_bad_values_drop_the_attribute(values):
    raw = _raw_attribute("release year") | {"values": values}
    assert validate_attribute(raw) is None


def test_an_attribute_with_no_value_first_template_is_dropped():
    raw = _raw_attribute("release year")
    raw["states"] = [
        "{entity} has {value}.",
        "{entity} is {value}.",
        "{entity} got {value}.",
        "{entity} uses {value}.",
    ]
    raw["changes"] = ["{entity} went to {value}.", "{entity} moved to {value}."]
    assert validate_attribute(raw) is None


def test_a_profile_needs_enough_valid_attributes_and_names():
    raw = {
        "names": ["Alpha One", "Beta Two", "Gamma Three"],
        "attributes": [_raw_attribute(f"n{i}") for i in range(6)],
    }
    assert validate_profile(raw, "d", "k", "train", 6, 3) is not None
    raw["attributes"][0]["values"] = []
    raw["attributes"][1]["values"] = []
    assert validate_profile(raw, "d", "k", "train", 6, 3) is None
    assert validate_profile(raw | {"names": ["Alpha One", "Alpha One", "Beta"]}, "d", "k", "train", 4, 3) is None


def test_a_fenced_reply_parses_and_text_does_not():
    assert parse_json('```json\n{"types": ["album"]}\n```') == {"types": ["album"]}
    assert parse_json("Here are some types: album") is None
    assert parse_json(None) is None


def test_every_fifth_type_of_a_domain_is_eval():
    splits = [split_of_type(index) for index in range(2 * EVAL_EVERY)]
    assert splits.count("eval") == 2 and splits[EVAL_EVERY - 1] == "eval"


def test_profiles_round_trip_through_a_file_by_split(tmp_path):
    path = tmp_path / "profiles.jsonl"
    profiles = _profiles(3) + _profiles(2, "eval")
    path.write_text("".join(json.dumps(profile_record(profile)) + "\n" for profile in profiles))
    assert load_profiles(path, "train") == profiles[:3]
    assert load_profiles(path, "eval") == profiles[3:]


def _replay(record: dict) -> dict:
    stored, edited = {}, set()
    for note in record["notes"]:
        key = (note["person"], note["attribute"])
        if note["kind"] == "state":
            assert key not in stored
            stored[key] = note["value"]
        elif note["kind"] in ("change", "retraction"):
            assert key in stored
            stored[key], edited = note["value"], edited | {key}
    expected = {}
    for question in record["questions"]:
        key = (question["person"], question["attribute"])
        if key not in stored:
            in_session = question["person"] in record["session"]
            expected[key] = (UNKNOWN, "absent_attribute" if in_session else "absent_person")
        elif stored[key] is None:
            expected[key] = (UNKNOWN, "retracted")
        else:
            expected[key] = (stored[key], "overwritten" if key in edited else "once")
    return expected


@pytest.mark.parametrize("facts", [1, 4, 16])
def test_every_answer_is_what_the_session_left_and_values_follow_a_space(facts):
    rng, profiles, asked = random.Random(0), _profiles(12), set()
    for _ in range(60):
        record = build_episode(rng, profiles, facts).record()
        got = {(q["person"], q["attribute"]): (q["answer"], q["kind"]) for q in record["questions"]}
        assert got == _replay(record)
        assert [note["kind"] for note in record["notes"]].count("state") == facts
        assert record["notes"][0].get("value_span", [1])[0] > 0
        for note in record["notes"]:
            if "value_span" in note:
                start, end = note["value_span"]
                assert record["session"][start:end] == note["value"] and record["session"][start - 1] == " "
        asked |= {q["kind"] for q in record["questions"]}
    if facts == 16:
        assert asked == set(KINDS)


def test_too_few_attributes_for_the_facts_are_refused():
    attribute = Attribute("n", ("1", "2"), ("{entity} {value}.",), (), (), ())
    profiles = [Profile("d", "k", "train", (f"Name {index}",), (attribute,)) for index in range(4)]
    with pytest.raises(ValueError, match="fewer than"):
        build_episode(random.Random(0), profiles, 4)
