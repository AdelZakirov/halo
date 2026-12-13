"""Memory episodes as Mini's chat tokens: the labels are each answer, led by a space, and its end token; the write
check reads at every token of each stated value, which are the tokens its answer has; padding writes nothing; an
ordinary conversation opens the first session or is asked with its reply alone labelled. Needs Mini's tokenizer in
the local Hugging Face cache."""

import random

import pytest
import torch

from memory.chat import ANSWER_CLOSE, ANSWER_FORMS, build_batch, reply, reply_mask, spoken
from memory.long_episodes import join_episodes
from memory.people import UNKNOWN, build_episode

transformers = pytest.importorskip("transformers")

MESSAGES = [
    {"role": "user", "content": "Name a colour."},
    {"role": "assistant", "content": "Blue."},
    {"role": "user", "content": "And another one?"},
    {"role": "assistant", "content": "Green, like grass."},
]


@pytest.fixture(scope="module")
def tokenizer():
    try:
        return transformers.AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini", local_files_only=True)
    except OSError:
        pytest.skip("Inkling-2-Mini's tokenizer is not in the local cache")


def _records(facts: int) -> list[dict]:
    rng = random.Random(0)
    return [build_episode(rng, facts, "train").record() for _ in range(6)]


@pytest.mark.parametrize("form", ANSWER_FORMS)
@pytest.mark.parametrize("mode", ["memory", "context"])
def test_the_labels_are_each_answer_and_its_end(tokenizer, mode, form):
    records = _records(16)
    batch = build_batch(tokenizer, records, mode, form)
    questions = [question for record in records for question in record["questions"]]
    assert len(questions) == len(batch.questions) == len(batch.kinds)
    for row, question in zip(batch.labels, questions, strict=True):
        answer, value_at = reply(question, form)
        assert tokenizer.decode(row[row != -100]) == answer + ANSWER_CLOSE
        assert answer[value_at:] == spoken(question["answer"])


def test_the_context_mode_puts_the_notes_before_each_question(tokenizer):
    records = _records(4)
    batch = build_batch(tokenizer, records, "context")
    for row, episode in zip(batch.questions, batch.episode_of.tolist(), strict=True):
        assert records[episode]["session"] in tokenizer.decode(row)


def _value_tokens(batch) -> list[tuple[int, list[int]]]:
    """The checked positions grouped by value, in order: (episode, positions), one value's positions consecutive."""
    groups = []
    for row, position in zip(
        batch.chunks[0].recall_rows.tolist(), batch.chunks[0].recall_positions.tolist(), strict=True
    ):
        if groups and groups[-1][0] == row and groups[-1][1][-1] == position - 1:
            groups[-1][1].append(position)
        else:
            groups.append((row, [position]))
    return groups


def test_the_write_check_reads_at_every_token_of_each_value_as_its_answer_has_them(tokenizer):
    records = _records(16)
    batch = build_batch(tokenizer, records, "memory")
    values = [note["value"] for record in records for note in record["notes"] if "value_span" in note]
    groups = _value_tokens(batch)
    assert len(values) == len(groups)
    assert (
        batch.chunks[0].notes[batch.chunks[0].recall_rows, batch.chunks[0].recall_positions] == batch.recall_targets
    ).all()
    for (row, positions), value in zip(groups, values, strict=True):
        tokens = batch.chunks[0].notes[row, positions].tolist()
        assert tokenizer.decode(tokens) == spoken(value)
        assert tokens == tokenizer(spoken(value), add_special_tokens=False)["input_ids"]
    assert any(len(positions) > 1 for _, positions in groups)


def test_the_final_check_wants_what_the_session_leaves(tokenizer):
    records = _records(16)
    batch = build_batch(tokenizer, records, "memory")
    stated, wanted = [], []
    for record in records:
        latest = {}
        for note in record["notes"]:
            if note["kind"] in ("state", "change", "retraction"):
                latest[note["person"], note["attribute"]] = note["value"] or UNKNOWN
        stated += [n["value"] for n in record["notes"] if "value_span" in n]
        wanted += [latest[n["person"], n["attribute"]] for n in record["notes"] if "value_span" in n]
    assert UNKNOWN in wanted and any(a != b for a, b in zip(stated, wanted, strict=True))
    start = 0
    for (_, positions), value, answer in zip(_value_tokens(batch), stated, wanted, strict=True):
        latest = batch.recall_latest[start : start + len(positions)].tolist()
        start += len(positions)
        if value == answer:
            assert latest == batch.recall_targets[start - len(positions) : start].tolist()
        else:
            assert latest[0] == tokenizer(spoken(answer), add_special_tokens=False)["input_ids"][0]
            assert latest[1:] == [-100] * (len(positions) - 1)


@pytest.mark.parametrize("form", ANSWER_FORMS)
def test_the_read_check_predicts_the_value_of_every_answer(tokenizer, form):
    records = _records(16)
    batch = build_batch(tokenizer, records, "memory", form)
    questions = [question for record in records for question in record["questions"]]
    assert (batch.questions[batch.read_rows, batch.read_positions + 1] == batch.read_targets).all()
    for row, question in enumerate(questions):
        targets = batch.read_targets[batch.read_rows == row]
        assert tokenizer.decode(targets) == spoken(question["answer"])
        assert targets.tolist() == tokenizer(spoken(question["answer"]), add_special_tokens=False)["input_ids"]


@pytest.mark.parametrize("form", ANSWER_FORMS)
def test_the_match_check_pairs_each_standing_value_with_the_note_that_stored_it_last(tokenizer, form):
    records = _records(16)
    batch = build_batch(tokenizer, records, "memory", form)
    questions = [(row, question) for row, record in enumerate(records) for question in record["questions"]]
    standing = [i for i, (_, question) in enumerate(questions) if question["kind"] in ("once", "overwritten")]
    assert batch.match_rows.tolist() == standing
    for match, (index, target) in enumerate(zip(batch.match_rows, batch.match_targets, strict=True)):
        row, question = questions[index]
        notes = [n for n in records[row]["notes"] if "value_span" in n]
        start = (batch.chunks[0].key_rows < row).sum().item()
        same = [
            start + i
            for i, n in enumerate(notes)
            if (n["person"], n["attribute"]) == (question["person"], question["attribute"])
        ]
        assert target == same[-1] and notes[target - start]["value"] == question["answer"]
        first = batch.questions[index, batch.match_positions[match] + 1]
        assert first == tokenizer(spoken(question["answer"]), add_special_tokens=False)["input_ids"][0]
        assert first == batch.chunks[0].notes[row, batch.chunks[0].key_positions[target]]
        wanted = torch.zeros(len(batch.chunks[0].key_rows), dtype=torch.bool)
        wanted[start : start + len(notes)] = True
        wanted[same[:-1]] = False
        assert batch.match_candidates[match].tolist() == wanted.tolist()
    episode_keys = torch.bincount(batch.chunks[0].key_rows)[batch.chunks[0].key_rows[batch.match_targets]]
    assert (batch.match_candidates.sum(1) < episode_keys).any(), "no overwritten fact left out an earlier note"


def test_only_the_notes_own_tokens_write(tokenizer):
    records = _records(16)
    batch = build_batch(tokenizer, records, "memory")
    for row, record in enumerate(records):
        rendered = tokenizer.apply_chat_template([{"role": "user", "content": record["session"]}], tokenize=False)
        length = len(tokenizer(rendered, add_special_tokens=False)["input_ids"])
        assert batch.chunks[0].writes[row].sum() == length
        assert batch.chunks[0].writes[row, :length].all()
    assert batch.chunks[0].writes.dtype == torch.bool


def test_the_mask_holds_each_reply_and_its_end(tokenizer):
    ids, mask = reply_mask(tokenizer, MESSAGES, 4096)
    kept = [token for token, keep in zip(ids, mask, strict=True) if keep]
    assert tokenizer.decode(kept) == "Blue." + ANSWER_CLOSE + "Green, like grass." + ANSWER_CLOSE


def test_a_conversation_with_no_reply_is_refused(tokenizer):
    with pytest.raises(ValueError, match="no reply"):
        reply_mask(tokenizer, MESSAGES[:1], 4096)


def test_an_ordinary_conversation_opens_the_notes_or_is_asked_with_its_reply_labelled(tokenizer):
    records = [record | {"chat": MESSAGES[:2], "asked_chat": MESSAGES[2:]} for record in _records(16)]
    plain, mixed = build_batch(tokenizer, _records(16), "memory"), build_batch(tokenizer, records, "memory")
    assert plain.chats.shape == (0, 1) and len(plain.chat_rows) == 0
    assert mixed.chat_rows.tolist() == list(range(len(records)))
    for row in range(len(records)):
        labelled = mixed.chats[row][mixed.chat_labels[row] != -100]
        assert tokenizer.decode(labelled) == "Green, like grass." + ANSWER_CLOSE
        notes = tokenizer.decode(mixed.chunks[0].notes[row, mixed.chunks[0].writes[row]])
        assert notes.index("Name a colour.") < notes.index("Blue.") < notes.index(records[row]["session"])
    assert (
        mixed.chunks[0].notes[mixed.chunks[0].recall_rows, mixed.chunks[0].recall_positions] == mixed.recall_targets
    ).all()
    assert mixed.questions.tolist() == plain.questions.tolist()


def test_each_second_session_gives_where_its_first_user_message_content_starts(tokenizer):
    records = _records(4)
    records[0] = {**records[0], "asked_chat": MESSAGES}
    batch = build_batch(tokenizer, records, "memory")
    questions = [question for record in records for question in record["questions"]]
    for row, at, question in zip(batch.questions, batch.question_content.tolist(), questions, strict=True):
        assert tokenizer.decode(row[at:]).startswith(question["text"])
    assert tokenizer.decode(batch.chats[0, batch.chat_content[0] :]).startswith(MESSAGES[0]["content"])


def test_a_teacher_batch_asks_each_question_after_its_notes_with_the_same_answer(tokenizer):
    records = _records(4)
    records[1] = {
        "session": "Notes about a trip.",
        "notes": [],
        "questions": [
            {"text": "Where?", "answer": "To the coast.", "kind": "study", "person": None, "attribute": None}
        ],
    }
    batch = build_batch(tokenizer, records, "slots", teacher=True)
    assert len(batch.teacher_questions) == len(batch.questions)
    for row, labels, teacher, teacher_labels, episode in zip(batch.questions, batch.labels, batch.teacher_questions,
                                                             batch.teacher_labels, batch.episode_of.tolist(),
                                                             strict=True):  # fmt: skip
        assert records[episode]["session"] in tokenizer.decode(teacher)
        assert records[episode]["session"] not in tokenizer.decode(row)
        assert teacher_labels[teacher_labels != -100].tolist() == labels[labels != -100].tolist()
    assert build_batch(tokenizer, records, "slots").teacher_questions is None


def test_a_text_that_states_no_value_gives_empty_integer_write_checks_and_reads_its_whole_answer(tokenizer):
    answer = "The recipe uses 4 salmon fillets."
    question = {"text": "How many fillets?", "answer": answer, "kind": "study", "person": None, "attribute": None}
    record = {
        "session": "Season 4 salmon fillets and sear them.",
        "form": "reply",
        "notes": [],
        "questions": [question],
    }
    batch = build_batch(tokenizer, [record], "memory", teacher=True)
    for owner, names in ((batch.chunks[0], ("recall_rows", "recall_positions", "key_rows", "key_positions")),
                         (batch, ("recall_targets", "recall_latest", "match_rows", "match_positions",
                                  "match_targets"))):  # fmt: skip
        for name in names:
            assert getattr(owner, name).dtype == torch.long and getattr(owner, name).numel() == 0, name
    answer_tokens = batch.questions[0][batch.labels[0] != -100][:-1]
    assert batch.read_rows.dtype == torch.long and batch.read_rows.tolist() == [0] * len(answer_tokens)
    assert batch.read_targets.tolist() == answer_tokens.tolist()
    assert batch.episode_of.dtype == torch.long and batch.episode_of.tolist() == [0]


def test_a_value_the_notes_state_in_other_words_is_read_but_not_matched(tokenizer):
    keyed = {
        "text": "Who owns the cache?",
        "answer": "Mira Solen",
        "kind": "once",
        "person": "text",
        "attribute": "q0",
    }
    reworded = {"text": "What changed?", "answer": "TTL cut to 120 s", "kind": "once", "person": "text",
                "attribute": "q1"}  # fmt: skip
    session = "lumen-cache owner: Mira Solen\nlumen-cache default TTL: 120 s, was 300 s"
    at = session.index("Mira Solen")
    record = {
        "session": session,
        "notes": [
            {
                "kind": "state",
                "person": "text",
                "attribute": "q0",
                "value": "Mira Solen",
                "span": [at, at + 10],
                "value_span": [at, at + 10],
            },
            {
                "kind": "state",
                "person": "text",
                "attribute": "q1",
                "value": "TTL cut to 120 s",
                "span": None,
                "value_span": None,
            },
        ],  # fmt: skip
        "questions": [keyed, reworded],
    }
    batch = build_batch(tokenizer, [record], "memory")
    assert batch.match_rows.tolist() == [0]
    assert batch.match_targets.tolist() == [0] and batch.chunks[0].key_rows.tolist() == [0]
    for row, question in enumerate((keyed, reworded)):
        assert tokenizer.decode(batch.read_targets[batch.read_rows == row]) == spoken(question["answer"])


def test_an_echo_holds_the_notes_twice_and_writes_and_checks_only_the_second_copy(tokenizer):
    records = _records(16)
    plain = build_batch(tokenizer, records, "memory")
    echo = build_batch(tokenizer, records, "memory", echo=True)
    for row, record in enumerate(records):
        writing = echo.chunks[0].writes[row].nonzero().flatten()
        first = writing[0].item()
        assert writing.tolist() == list(range(first, first + len(writing)))
        assert tokenizer.decode(echo.chunks[0].notes[row, :first]).count(record["session"]) == 1
        assert tokenizer.decode(echo.chunks[0].notes[row, writing]).startswith(" " + record["session"])
    assert echo.chunks[0].writes[echo.chunks[0].recall_rows, echo.chunks[0].recall_positions].all()
    assert echo.chunks[0].writes[echo.chunks[0].key_rows, echo.chunks[0].key_positions].all()
    for batch in (plain, echo):
        last = batch.chunks[0].writes.int().cumsum(1).argmax(1)  # the last writing token of each session
        assert batch.chunks[0].lengths.tolist() == (last + 1).tolist()
    assert (plain.chunks[0].lengths == plain.chunks[0].writes.sum(1)).all() and (
        echo.chunks[0].lengths > echo.chunks[0].writes.sum(1)
    ).all()
    assert (
        echo.chunks[0].notes[echo.chunks[0].recall_rows, echo.chunks[0].recall_positions] == echo.recall_targets
    ).all()
    for name in ("recall_targets", "recall_latest", "questions", "labels", "match_targets", "match_positions",
                 "read_positions", "read_targets"):  # fmt: skip
        assert torch.equal(getattr(echo, name), getattr(plain, name)), name
    for name in ("recall_rows", "key_rows", "episodes"):
        assert torch.equal(getattr(echo.chunks[0], name), getattr(plain.chunks[0], name)), name


def test_a_value_that_opens_the_notes_is_refused_alone_and_written_and_taught_from_the_echo(tokenizer):
    session = "Valencia is where Ada Quist lives. It rained all week."
    city = {"kind": "state", "person": "Ada Quist", "attribute": "city", "value": "Valencia", "span": [0, 34]}
    filler = {"kind": "filler", "person": None, "attribute": None, "value": None, "span": [35, len(session)]}
    question = {"text": "Where does Ada Quist live?", "answer": "Valencia", "kind": "once", "person": "Ada Quist",
                "attribute": "city"}  # fmt: skip
    record = {"session": session, "notes": [city | {"value_span": [0, 8]}, filler], "questions": [question]}
    with pytest.raises(ValueError, match="does not follow a space"):
        build_batch(tokenizer, [record], "memory")
    batch = build_batch(tokenizer, [record], "memory", echo=True)
    assert tokenizer.decode(batch.recall_targets) == spoken("Valencia")
    assert (
        batch.chunks[0].writes[0, batch.chunks[0].recall_positions].all()
        and not batch.chunks[0].writes[0, : batch.chunks[0].recall_positions[0]].all()
    )
    first = batch.questions[0, batch.match_positions[0] + 1]
    assert first == batch.chunks[0].notes[0, batch.chunks[0].key_positions[0]] == batch.recall_targets[0]
    taught = build_batch(tokenizer, [record], "hybrid", teacher=True, echo=True)
    assert session in tokenizer.decode(taught.teacher_questions[0])
    assert (
        taught.teacher_labels[0][taught.teacher_labels[0] != -100].tolist()
        == taught.labels[0][taught.labels[0] != -100].tolist()
    )


def test_a_session_cut_into_pieces_writes_each_piece_after_the_ones_before_it(tokenizer):
    episodes = _records(16)
    records = [join_episodes(episodes[:3]), episodes[3]]
    words = max(len(episode["session"].split()) for episode in episodes[:3])
    batch = build_batch(tokenizer, records, "memory", echo=True, chunk_words=words)
    assert [chunk.episodes.tolist() for chunk in batch.chunks] == [[0, 1], [0], [0]]
    pieces = [[episode["session"] for episode in episodes[:3]], [episodes[3]["session"]]]
    for index, chunk in enumerate(batch.chunks):
        for row, episode in enumerate(chunk.episodes.tolist()):
            assert tokenizer.decode(chunk.notes[row, chunk.writes[row]]).startswith(" " + pieces[episode][index])
            assert chunk.writes[row, chunk.lengths[row] :].sum() == 0
    recalled = torch.cat([chunk.notes[chunk.recall_rows, chunk.recall_positions] for chunk in batch.chunks])
    assert recalled.tolist() == batch.recall_targets.tolist()
    keys = [(chunk, row, position) for chunk in batch.chunks
            for row, position in zip(chunk.key_rows.tolist(), chunk.key_positions.tolist(), strict=True)]  # fmt: skip
    key_episodes = torch.tensor([chunk.episodes[row].item() for chunk, row, _ in keys])
    questions = [question for record in records for question in record["questions"]]
    for match, (index, target) in enumerate(zip(batch.match_rows.tolist(), batch.match_targets.tolist(), strict=True)):
        chunk, row, position = keys[target]
        first = batch.questions[index, batch.match_positions[match] + 1]
        assert first == chunk.notes[row, position]
        assert first == tokenizer(spoken(questions[index]["answer"]), add_special_tokens=False)["input_ids"][0]
        episode = batch.episode_of[index].item()
        assert key_episodes[target] == episode and not batch.match_candidates[match, key_episodes != episode].any()
    assert {key_episodes[target].item() for target in batch.match_targets.tolist()} == {0, 1}
    assert any(keys[target][0] is batch.chunks[2] for target in batch.match_targets.tolist())


def test_a_session_within_one_piece_gives_the_batch_of_the_whole_session(tokenizer):
    records = _records(16)
    whole, cut = (build_batch(tokenizer, records, "memory", echo=True, chunk_words=words) for words in (0, 10**6))
    assert len(cut.chunks) == 1
    for name in ("notes", "writes", "lengths", "episodes", "recall_rows", "recall_positions", "key_rows",
                 "key_positions"):  # fmt: skip
        assert torch.equal(getattr(whole.chunks[0], name), getattr(cut.chunks[0], name)), name
    for name in ("recall_targets", "recall_latest", "match_targets", "match_candidates", "questions", "labels"):
        assert torch.equal(getattr(whole, name), getattr(cut, name)), name


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
