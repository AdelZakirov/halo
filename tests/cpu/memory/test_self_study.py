"""Self-study questions: only distinct lines ending with a question mark count, their list marks removed, at most as
many as asked."""

from memory.self_study import parse_questions


def test_questions_are_the_distinct_question_lines_without_their_list_marks():
    reply = "Here are some questions:\n1. Who wrote it?\n- Why?\n\n* Who wrote it?\n3) When was it sent?\nA statement."
    assert parse_questions(reply, 5) == ["Who wrote it?", "Why?", "When was it sent?"]
    assert parse_questions(reply, 2) == ["Who wrote it?", "Why?"]
