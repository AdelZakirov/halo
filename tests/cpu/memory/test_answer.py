"""memory.answer labels a wrong reply by what it holds: an earlier value of the asked fact, another person's value of
the attribute, a refusal, or something else, and grades a long answer by the words a reply repeats."""

from memory.answer import miss, overlap, summarize

NOTES = [
    {"kind": "state", "person": "Rosalind Yilmaz", "attribute": "city", "value": "Yerevan"},
    {"kind": "state", "person": "Marten Yamazaki", "attribute": "city", "value": "Oslo"},
    {"kind": "state", "person": "Marten Yamazaki", "attribute": "employer", "value": "Lima Foods"},
    {"kind": "change", "person": "Rosalind Yilmaz", "attribute": "city", "value": "Lima"},
]
QUESTION = {"kind": "overwritten", "person": "Rosalind Yilmaz", "attribute": "city", "answer": "Lima"}


def test_a_right_reply_is_no_miss():
    assert miss("Lima.", QUESTION, NOTES) is None


def test_a_wrong_reply_is_labelled_by_the_value_it_holds():
    assert miss("Yerevan", QUESTION, NOTES) == "earlier"
    assert miss("Oslo", QUESTION, NOTES) == "other_person"
    assert miss("I don't know.", QUESTION, NOTES) == "unknown"
    assert miss("Paris", QUESTION, NOTES) == "other"


def test_a_long_answer_is_graded_by_the_words_it_repeats():
    answer = "The roof leaked twice, so we called Pello."
    assert overlap("the roof leaked twice so we called pello", answer) == (1.0, 1.0)
    prefix, similarity = overlap("The roof broke twice, so we called Pello.", answer)
    assert prefix == 2 / 8 and similarity == 7 / 8
    assert overlap("", answer) == (0.0, 0.0)


def test_passage_replies_are_summed_up_by_answer_length_shortest_first():
    answers = ["one two three", " ".join(["word"] * 50), " ".join(["word"] * 12)]
    replies = [
        {"kind": "passage_rest", "answer": answer, "reply": answer, "exact": True, "lenient": True, "settled": True,
         "prefix": 1.0, "similarity": 1.0, "miss": None}
        for answer in answers
    ]  # fmt: skip
    by_length = summarize(replies)["passage_rest"]["by_length"]
    assert list(by_length) == ["<8 words", "8-20 words", "41-70 words"]
    assert all(group["questions"] == 1 for group in by_length.values())
