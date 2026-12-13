"""Text episodes: an answer is kept only where it stands in the text after a space and before no letter or digit, each
kept answer is a note whose value span holds it, and unanswerable questions ask for unknown."""

from memory.long_episodes import windows
from memory.people import UNKNOWN
from memory.text_facts import find_value, text_episode, windowed_episode

TEXT = "The bridge opened in 1887. Its engineer, Ada Lund, used 2400 tonnes of steel. Ada Lunderson visited later."


def test_a_value_stands_after_a_space_and_before_no_letter_or_digit():
    assert find_value(TEXT, "1887") == TEXT.index("1887")
    assert find_value(TEXT, "Ada Lund") == TEXT.index("Ada Lund")
    assert find_value(TEXT, "240") is None  # inside 2400
    assert find_value(TEXT, "The bridge") is None  # opens the text, after no space
    assert find_value(TEXT, "1888") is None
    assert find_value("x (Ada Lund) and Ada Lund.", "Ada Lund") == 17  # the first after a space, not after "("


def test_the_episode_keeps_answers_that_stand_in_the_text_and_asks_unknowns():
    reply = {
        "answerable": [
            {"question": "When did the bridge open?", "answer": "1887."},
            {"question": "Who engineered the bridge?", "answer": "Ada Lund"},
            {"question": "How much steel went into the bridge?", "answer": "2500 tonnes"},  # not in the text
            {"question": "Who engineered the bridge?", "answer": "Ada Lund"},  # asked twice
            {"question": "What did the engineer use", "answer": "steel"},  # no question mark
        ],
        "unanswerable": ["What did the bridge cost?", 3],
    }
    episode = text_episode(TEXT, "history", reply)
    assert [(q["answer"], q["kind"]) for q in episode["questions"]] == [
        ("1887", "once"), ("Ada Lund", "once"), (UNKNOWN, "absent_attribute"),
    ]  # fmt: skip
    assert len({q["attribute"] for q in episode["questions"]}) == 3
    for note in episode["notes"]:
        start, end = note["value_span"]
        assert TEXT[start:end] == note["value"] and TEXT[start - 1] == " " and note["kind"] == "state"
    asked = {(q["person"], q["attribute"]) for q in episode["questions"] if q["kind"] == "once"}
    assert asked == {(note["person"], note["attribute"]) for note in episode["notes"]}


def test_a_reply_with_no_answer_in_the_text_gives_no_episode():
    assert text_episode(TEXT, "history", {"answerable": [{"question": "Who?", "answer": "Bob"}]}) is None
    assert text_episode(TEXT, "history", None) is None


def test_windows_group_paragraphs_up_to_the_budget_and_join_back():
    text = "one two three\n\nfour five\n\nsix seven eight nine ten eleven\n\ntwelve"
    parts = windows(text, 5)
    assert parts == ["one two three\n\nfour five", "six seven eight nine ten eleven", "twelve"]
    assert "\n\n".join(parts) == text


def test_a_windowed_episode_keeps_each_windows_answers_at_their_place_in_the_text():
    text = TEXT + "\n\nThe ferry Kestrel carries 310 cars daily.\n\nNothing here."
    parts = windows(text, 20)
    assert len(parts) == 2  # the 18 words of TEXT, then the ferry with the paragraph after it
    replies = [
        {"answerable": [{"question": "When did the bridge open?", "answer": "1887"}]},
        {"answerable": [{"question": "How many cars does the ferry carry?", "answer": "310 cars"}]},
    ]
    episode = windowed_episode(text, "history", parts, replies)
    assert episode["session"] == text and episode["form"] == "history"
    for note in episode["notes"]:
        start, end = note["value_span"]
        assert text[start:end] == note["value"] and text[start - 1] == " "
    assert [q["answer"] for q in episode["questions"]] == ["1887", "310 cars"]
    assert windowed_episode(text, "history", parts, [None, None]) is None
