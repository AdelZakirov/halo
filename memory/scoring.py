"""How a reply is scored against an answer: exact; lenient (it holds the answer, or for unknown it says it does not
know); or settled, which also takes a reply that rewords most of a long answer or gives a part of the answer; and the
reward a sampled reply earns (memory.rollouts)."""

import re
from collections import Counter

from memory.people import UNKNOWN

DOES_NOT_KNOW = re.compile(
    r"\bunknown\b|\b(do not|don't|doesn't|does not) (know|say|state|mention|contain|specify)\b|"
    r"\bnot (mentioned|stated|specified|known|sure)\b|\bno (information|record|mention)\b|"
    r"\bnot (been )?(told|given|provided)\b|\bcannot be determined\b"
)

LONG_ANSWER_WORDS = 4
LONG_ANSWER_RECALL = 0.7
SHORT_REPLY_PRECISION = 0.8
FUNCTION_WORDS = frozenset(
    {"a", "an", "the", "of", "and", "or", "to", "in", "on", "at", "for", "by", "with", "is", "was"}
)


def normal(text: str) -> str:
    """The text stripped of surrounding spaces and full stops, lowercased."""
    return text.strip().strip(".").strip().lower()


def words(text: str) -> list[str]:
    """The text's words, lowercased, without punctuation."""
    return [word for word in (re.sub(r"[^\w']", "", word.lower()) for word in text.split()) if word]


def recall(reply: str, answer: str) -> float:
    """The share of the answer's words that the reply holds, each as often as the answer has it (1 for no words)."""
    wanted = Counter(words(answer))
    held = Counter(words(reply)) & wanted
    return sum(held.values()) / sum(wanted.values()) if wanted else 1.0


def score(reply: str, answer: str) -> tuple[bool, bool]:
    """Whether the reply is the answer, and whether it contains it (for unknown: says it does not know)."""
    exact = normal(reply) == normal(answer)
    if answer == UNKNOWN:
        return exact, bool(DOES_NOT_KNOW.search(normal(reply)))
    return exact, normal(answer) in normal(reply) and not DOES_NOT_KNOW.search(normal(reply))


def settles(reply: str, answer: str) -> bool:
    """Whether a reader's reply gives the answer: holds it whole; or, when it does not say it does not know, holds
    LONG_ANSWER_RECALL of the words of an answer of LONG_ANSWER_WORDS or more, which a reader shortens or rewords; or
    is a part of the answer, SHORT_REPLY_PRECISION of its words in it, with a word that is not a function word."""
    if score(reply, answer)[1]:
        return True
    if DOES_NOT_KNOW.search(normal(reply)):
        return False
    if len(words(answer)) >= LONG_ANSWER_WORDS and recall(reply, answer) >= LONG_ANSWER_RECALL:
        return True
    return recall(answer, reply) >= SHORT_REPLY_PRECISION and bool(set(words(reply)) - FUNCTION_WORDS)


def reward(reply: str, answer: str) -> float:
    """A sampled reply's reward in [0, 1]: for unknown, whether it says it does not know; else the F1 of its words
    against the answer's, so that a reply that lists guesses or gives a fragment earns less than the answer, and one
    that says it does not know earns nothing."""
    if answer == UNKNOWN:
        return float(score(reply, answer)[1])
    if DOES_NOT_KNOW.search(normal(reply)):
        return 0.0
    held = sum((Counter(words(reply)) & Counter(words(answer))).values())
    if not held:
        return 0.0
    precision, coverage = held / len(words(reply)), held / len(words(answer))
    return 2 * precision * coverage / (precision + coverage)
