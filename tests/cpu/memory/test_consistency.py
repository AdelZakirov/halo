"""The consistency check keeps a question only when the reader's reply holds its answer, and an unknown only when the
finder says the whole text does not answer it; each answerable question is read with the piece that holds its value."""

from memory.consistency import check_episode, parse_numbered, reader_jobs
from memory.long_episodes import join_episodes
from memory.scoring import settles
from memory.text_facts import text_episode

TEXTS = ["The bridge opened in 1887. Its engineer was Ada Lund.", "The ferry Kestrel carries 310 cars each day."]
REPLIES = [
    {"answerable": [{"question": "When did the bridge open?", "answer": "1887"},
                    {"question": "Who engineered the bridge?", "answer": "Ada Lund"}],
     "unanswerable": ["What did the bridge cost?"]},
    {"answerable": [{"question": "How many cars does the ferry carry?", "answer": "310 cars"}],
     "unanswerable": ["Who built the ferry?"]},
]  # fmt: skip
EPISODE = join_episodes([text_episode(text, "history", reply) for text, reply in zip(TEXTS, REPLIES, strict=True)])


class Reader:
    """Answers 1887 and 310 cars right and the engineer wrong, seeing only its piece."""

    def reply(self, prompt: str, max_tokens: int) -> str:
        if "bridge" in prompt and "ferry" in prompt:
            raise AssertionError("a reader saw a piece beyond its own")
        return "1. 1887\n2. Bob Hale" if "bridge" in prompt else "1. It carries 310 cars."


class Finder:
    """Finds the ferry's builder answered somewhere in the text."""

    def reply(self, prompt: str, max_tokens: int) -> str:
        return '{"answered": [2]}'


def test_parse_numbered_takes_each_numbered_line_once():
    assert parse_numbered("1. a\n3) c\n1. again\nnoise", 3) == ["a", None, "c"]
    assert parse_numbered(None, 2) == [None, None]


def test_each_answerable_question_is_read_with_its_own_piece():
    jobs = reader_jobs(EPISODE, 10)
    assert [piece for piece, _ in jobs] == TEXTS
    assert [[EPISODE["questions"][i]["answer"] for i in indices] for _, indices in jobs] == [["1887", "Ada Lund"],
                                                                                             ["310 cars"]]  # fmt: skip


def test_only_settled_questions_stay():
    checked, counts = check_episode(EPISODE, Reader(), Finder(), 10)
    assert [question["text"] for question in checked["questions"]] == [
        "When did the bridge open?", "What did the bridge cost?", "How many cars does the ferry carry?"]  # fmt: skip
    assert counts[("dropped", "once")] == 1 and counts[("dropped", "absent_attribute")] == 1


def test_a_long_answer_reworded_settles_and_a_wrong_one_does_not():
    answer = "the word transition penalties of the digit grammar"
    assert settles("They tweaked the transition penalties of the digit grammar.", answer)
    assert not settles("They tweaked the grammar.", answer)
    assert not settles("Unknown; the text does not say, penalties of the digit grammar", answer)
    assert settles("It opened in 1887.", "1887") and not settles("It opened in 1888.", "1887")


def test_a_reply_that_is_a_part_of_the_answer_settles():
    assert settles("chainsaw", "a chainsaw") and settles("taxi driver", "a New York City taxi driver")
    assert not settles("the", "the bridge") and not settles("Oslo", "a New York City taxi driver")


class SecondReader(Reader):
    """Names the engineer only when asked a second time, and then about the engineer alone."""

    def __init__(self):
        self.prompts = []

    def reply(self, prompt: str, max_tokens: int) -> str:
        self.prompts.append(prompt)
        if "bridge" in prompt and len(self.prompts) > 1:
            assert "When did the bridge open?" not in prompt
            return "1. Ada Lund"
        return super().reply(prompt, max_tokens)


def test_a_question_the_first_reply_misses_is_read_again():
    checked, counts = check_episode(EPISODE, SecondReader(), Finder(), 10)
    assert "Who engineered the bridge?" in [question["text"] for question in checked["questions"]]
    assert counts[("dropped", "once")] == 0
