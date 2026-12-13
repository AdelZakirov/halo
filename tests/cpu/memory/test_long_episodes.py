"""Long episodes: joined pieces keep every note's spans on its own value, no two pieces share a fact, an answer's
position says where it stands, and an episode asks what it is told from distinct pieces."""

import random

from memory.long_episodes import build_long_episode, join_episodes, piece_spans
from memory.text_facts import text_episode

TEXTS = [
    "The bridge opened in 1887. Its engineer, Ada Lund, used 2400 tonnes of steel.",
    "The ferry Kestrel carries 310 cars and sails from Brann at 06:40 each day.",
    "Version 4.2 of the parser dropped support for tabs and added a strict mode.",
]
REPLIES = [
    {"answerable": [{"question": "When did the bridge open?", "answer": "1887"},
                    {"question": "Who engineered the bridge?", "answer": "Ada Lund"}],
     "unanswerable": ["What did the bridge cost?"]},
    {"answerable": [{"question": "How many cars does the ferry carry?", "answer": "310 cars"}], "unanswerable": []},
    {"answerable": [{"question": "Which version dropped tabs?", "answer": "4.2"}], "unanswerable": ["Who wrote it?"]},
]  # fmt: skip
PIECES = [text_episode(text, "history", reply) for text, reply in zip(TEXTS, REPLIES, strict=True)]


def test_joined_notes_point_at_their_values_and_facts_stay_apart():
    episode = join_episodes(PIECES)
    session = episode["session"]
    for note in episode["notes"]:
        start, end = note["value_span"]
        assert session[start:end] == note["value"] and session[start - 1] == " "
    assert len({note["attribute"] for note in episode["notes"]}) == len(episode["notes"]) == 4
    asked = {(q["person"], q["attribute"]) for q in episode["questions"] if q["kind"] == "once"}
    assert asked == {(note["person"], note["attribute"]) for note in episode["notes"]}


def test_position_is_where_the_answer_stands():
    episode = join_episodes(PIECES)
    positions = {q["answer"]: q["position"] for q in episode["questions"] if q["kind"] == "once"}
    assert positions["1887"] < positions["310 cars"] < positions["4.2"] < 1
    start = episode["session"].index(" 4.2") + 1
    assert positions["4.2"] == round(start / len(episode["session"]), 4)
    assert all("position" not in q for q in episode["questions"] if q["kind"] == "absent_attribute")


def test_an_episode_asks_its_counts_from_distinct_pieces():
    episode = build_long_episode(random.Random(0), PIECES, words=1000, answerable=3, absent=1)
    assert episode["session"].count("1887") == 1  # no piece twice, though the budget wants more than the pool has
    kinds = [q["kind"] for q in episode["questions"]]
    assert kinds.count("once") == 3 and kinds.count("absent_attribute") == 1


def test_pieces_end_at_paragraphs_then_sentences_and_never_inside_a_value():
    text = "One two three four. Five six.\n\nSeven eight nine ten eleven twelve. Thirteen fourteen fifteen sixteen."
    assert piece_spans(text, 100) == [(0, len(text))]
    pieces = [text[start:end] for start, end in piece_spans(text, 6)]
    assert pieces == ["One two three four. Five six.", "Seven eight nine ten eleven twelve.",
                      "Thirteen fourteen fifteen sixteen."]  # fmt: skip
    value = (text.index("eleven"), text.index("fifteen") + len("fifteen"))
    spans = piece_spans(text, 6, [value])
    assert all(not (start < value[1] and end > value[0]) or (start <= value[0] and end >= value[1])
               for start, end in spans)  # fmt: skip
    assert " ".join(text[start:end] for start, end in spans).split() == text.split()
    words = " ".join(f"w{i}" for i in range(50))
    assert [len(words[start:end].split()) for start, end in piece_spans(words, 20)] == [20, 20, 10]
