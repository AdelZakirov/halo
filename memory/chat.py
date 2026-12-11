"""Memory episodes (memory.people records) as token tensors for a chat model. The first session is one user message
holding the notes; each question is its own short conversation, a user message and the model's answer, and only the
answer and its end token are labelled. A value always follows a space, in the notes and in the answer, so it has the
same tokens in both; the tokens of each value span are where the write check reads. The match check pairs each
question about a value that stands with the note that stored it last: the query before the answer's value should find
that note's key among the keys of its episode's other facts. An episode with ordinary conversations (memory.chats)
opens its first session with `chat`, before the notes, and asks `asked_chat` as a row of its own, the reply
labelled, and `asked_text`, a plain text (code, an article) sent as a user message, as a row whose message is all
labelled, so that a gate learns to stay closed on it. Each second session also gives where its first user message's content starts, where a memory of vectors
(memory.slots) goes in. With `teacher`, a batch also holds each question as mode `context` asks it, for a teacher that
reads the notes. With `chunk_words` a long first session is cut into pieces, each its own first
session (Chunk), which the memory writes one after another. A question with sampled replies (memory.rollouts) also
asks each reply whose reward is off its group's mean as a policy row, labelled with the reply as sampled and carrying
its advantage and its tokens' log-probabilities at sampling time."""

from dataclasses import dataclass, field

import torch
from transformers import PreTrainedTokenizerBase

from memory.long_episodes import piece_spans
from memory.people import ATTRIBUTES, UNKNOWN, in_context

CONTENT_OPEN = "<|content_text|>"
USER_OPEN = "<|message_user|>" + CONTENT_OPEN
ANSWER_OPEN = "<|message_model|>" + CONTENT_OPEN
ANSWER_CLOSE = "<|end_message|>"
CHAT_TOKENS = 768  # an asked conversation's tokens, cut


@dataclass
class Chunk:
    """The k-th piece of the first sessions that have one, written after their pieces before it. Its rows are those
    episodes in order; chunk 0 holds every episode of the batch."""

    notes: torch.Tensor  # [rows, tokens]: the piece as its own first session, right-padded
    writes: torch.Tensor  # [rows, tokens] bool: its own tokens from the writing copy of the piece
    lengths: torch.Tensor  # [rows]: its own tokens, before its padding
    episodes: torch.Tensor  # [rows]: the batch episode of each row
    recall_rows: torch.Tensor  # [value tokens]: the row of each token of a stated or changed value in this piece
    recall_positions: torch.Tensor  # [value tokens]: the token's position in the row
    key_rows: torch.Tensor  # [stored values]: the row of each note in this piece that stores a value
    key_positions: torch.Tensor  # [stored values]: the position of its value's first token in the row


@dataclass
class Batch:
    chunks: list[Chunk]  # the first sessions, one piece each without chunk_words
    recall_targets: torch.Tensor  # [value tokens]: the token at each chunk's recall positions, chunk after chunk
    recall_latest: torch.Tensor  # [value tokens]: what the session leaves there: the token while its value stands,
    # else the first token of the fact's latest value or of unknown at the value's first token and -100 after it
    questions: torch.Tensor  # [questions, tokens]: one second session per question, right-padded
    labels: torch.Tensor  # [questions, tokens]: the answer and its end token, -100 elsewhere
    read_rows: torch.Tensor  # [value tokens]: the question of each token of the value in its answer
    read_positions: torch.Tensor  # [value tokens]: the position before that token, where it is predicted
    read_targets: torch.Tensor  # [value tokens]: that token
    episode_of: torch.Tensor  # [questions]: the episode each question asks about
    kinds: list[str]
    match_rows: torch.Tensor  # [matches]: each question whose answer is a value that stands (once, overwritten)
    match_positions: torch.Tensor  # [matches]: the position before its answer's first value token
    match_targets: torch.Tensor  # [matches]: the stored value its fact's last note wrote, an index into the chunks'
    # stored values taken chunk after chunk
    match_candidates: torch.Tensor  # [matches, stored values] bool: the stored values of its episode, without its
    # fact's earlier notes
    chats: torch.Tensor  # [asked conversations, tokens]: each episode's asked_chat, right-padded; [0, 1] without
    chat_labels: torch.Tensor  # [asked conversations, tokens]: the reply and its end token, -100 elsewhere
    chat_rows: torch.Tensor  # [asked conversations]: the episode each belongs to
    question_content: torch.Tensor  # [questions]: where each one's first user message content starts
    chat_content: torch.Tensor  # [asked conversations]: the same for each asked conversation
    policy: torch.Tensor  # [questions] bool: the rows that ask a sampled reply, not the answer
    advantages: torch.Tensor  # [questions]: a policy row's reward less its group's mean, 0 on the other rows
    old_log_probs: torch.Tensor  # [questions, tokens]: a policy row's log-probability of each labelled token at
    # sampling time, 0 elsewhere
    teacher_questions: torch.Tensor | None = field(default=None)  # [questions, tokens]: each question with its
    # episode's notes before it in one message (mode context), right-padded; with build_batch's teacher only
    teacher_labels: torch.Tensor | None = field(default=None)  # [questions, tokens]: their answers, as `labels`


@dataclass(frozen=True)
class FirstSession:
    text: str  # in the chat template
    ids: list[int]
    offsets: list[tuple[int, int]]  # each token's characters in text
    start: int  # where the copy of the notes that writes starts in text
    writes_from: int  # the first token that writes


def _tokens(tokenizer: PreTrainedTokenizerBase, messages: list[dict]) -> tuple[str, list[int], list[tuple[int, int]]]:
    text = tokenizer.apply_chat_template(messages, tokenize=False)
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    return text, encoded["input_ids"], encoded["offset_mapping"]


def first_session(
    tokenizer: PreTrainedTokenizerBase, session: str, echo: bool, opening: list[dict] | None = None
) -> FirstSession:
    """The first session: the opening conversation, then one user message holding the notes, from whose start every
    token writes. With echo the message holds the notes twice, a space apart, and only the second copy writes, from
    the token that holds that space, so that each of its tokens has seen the whole notes, a name that follows a value
    included."""
    content = f"{session} {session}" if echo else session
    text, ids, offsets = _tokens(tokenizer, [*(opening or []), {"role": "user", "content": content}])
    start = text.index(content) + (len(session) + 1 if echo else 0)
    writes_from = next(i for i, (_, end) in enumerate(offsets) if end >= start) if echo else 0
    return FirstSession(text, ids, offsets, start, writes_from)


def _pad(rows: list[list], value: float, dtype: torch.dtype = torch.long) -> torch.Tensor:
    width = max((len(row) for row in rows), default=1)
    return torch.tensor([row + [value] * (width - len(row)) for row in rows], dtype=dtype).view(len(rows), width)


def after_first(ids: list[int], opener: list[int]) -> int:
    """The position right after the first run of the tokens `opener` in ids."""
    for end in range(len(opener), len(ids) + 1):
        if ids[end - len(opener) : end] == opener:
            return end
    raise ValueError(f"no {USER_OPEN!r} opens a user message in a second session, where its memory would go")


def reply_mask(tokenizer: PreTrainedTokenizerBase, messages: list[dict], max_tokens: int) -> tuple[list, list]:
    """A conversation's token ids in the chat template, cut at max_tokens, and a mask that is True on each reply's
    tokens and its closing token, the tokens a chat model is trained to write."""
    text = tokenizer.apply_chat_template(messages, tokenize=False)
    ids = tokenizer(text, add_special_tokens=False)["input_ids"][:max_tokens]
    opener = tokenizer(ANSWER_OPEN, add_special_tokens=False)["input_ids"]
    close = tokenizer.convert_tokens_to_ids(ANSWER_CLOSE)
    mask, inside = [], False
    for index, token in enumerate(ids):
        mask.append(inside)
        if ids[index + 1 - len(opener) : index + 1] == opener:
            inside = True
        elif token == close:
            inside = False
    if not any(mask):
        raise ValueError(f"no reply opens with {ANSWER_OPEN!r} in the templated conversation: {text[:300]!r}")
    return ids, mask


ANSWER_FORMS = ("short", "named")


def spoken(value: str) -> str:
    """A value as it follows a word, with the space its tokens carry."""
    return " " + value


def reply(question: dict, form: str) -> tuple[str, int]:
    """The model's message for a question, and where its value (from the space before it) starts in it. `short` is
    the value alone; `named` names the fact first ("Ada Byron's employer: Kestrel Labs"), so that the value comes, as
    in the notes, right after its subject."""
    if form == "short":
        return spoken(question["answer"]), 0
    subject = f"{question['person']}'s {ATTRIBUTES[question['attribute']].noun}:"
    return subject + spoken(question["answer"]), len(subject)


def answer_row(tokenizer: PreTrainedTokenizerBase, asked: str, said: str) -> tuple[list, list, int, list[int]]:
    """A second session that asks `asked` and answers `said`: its token ids, their characters, where the answer
    starts in its text and the positions of the answer's tokens and its end token, the tokens it labels."""
    text, ids, offsets = _tokens(
        tokenizer, [{"role": "user", "content": asked}, {"role": "assistant", "content": said}]
    )
    begin = text.rindex(ANSWER_OPEN) + len(ANSWER_OPEN)
    end = begin + len(said) + len(ANSWER_CLOSE)
    if text[begin:end] != said + ANSWER_CLOSE:
        raise ValueError(f"the chat template does not render the answer as {ANSWER_OPEN}answer{ANSWER_CLOSE}")
    return ids, offsets, begin, [i for i, (first, _) in enumerate(offsets) if begin <= first < end]


def policy_rows(question: dict) -> list[tuple[str, float, list[float]]]:
    """A question's sampled replies (memory.rollouts) as (reply, advantage, log-probabilities): each reward less the
    mean of its question's samples, the replies at that mean left out, as they carry no gradient."""
    samples = question.get("samples") or []
    if not samples:
        return []
    mean = sum(sample["reward"] for sample in samples) / len(samples)
    return [
        (sample["reply"], sample["reward"] - mean, sample["old_log_probs"])
        for sample in samples
        if sample["reward"] != mean
    ]


def _piece_of(starts: list[int], pieces: list[str], span: list[int]) -> int:
    """The piece of a session, cut into `pieces` that start at `starts`, that holds the characters of `span`."""
    index = max(i for i, at in enumerate(starts) if at <= span[0])
    if span[1] > starts[index] + len(pieces[index]):
        raise ValueError(f"a value crosses the end of a piece of its session: {span}")
    return index


def build_batch(
    tokenizer: PreTrainedTokenizerBase,
    records: list[dict],
    mode: str,
    form: str = "short",
    teacher: bool = False,
    echo: bool = False,
    chunk_words: int = 0,
) -> Batch:
    """The tensors of a list of memory.people records, the answers in ANSWER_FORMS `form`. In mode `context` each
    question's message starts with the notes and the first session is empty. With `teacher` also each question as
    mode `context` asks it (`teacher_questions`, `teacher_labels`). With `echo` the first session holds the notes
    twice and the writes and the write checks are on the second copy (first_session). With `chunk_words` each
    session is cut into pieces of at most that many words, never inside a value (memory.long_episodes.piece_spans),
    each piece a first session of its own, the opening conversation before the first; 0 keeps each session whole."""
    pieces_of, matched = [], []  # per episode its pieces' (ids, writes_from, recalls, keys); (row, fact) per match
    questions, labels, episode_of, kinds = [], [], [], []
    read_rows, read_positions, read_targets = [], [], []
    match_rows, match_positions = [], []
    policy, advantages, old_log_probs = [], [], []
    chats, chat_labels, chat_rows = [], [], []
    user_open = tokenizer(USER_OPEN, add_special_tokens=False)["input_ids"]
    for row, record in enumerate(records):
        values = [tuple(note["value_span"]) for note in record["notes"] if note.get("value_span") is not None]
        spans = piece_spans(record["session"], chunk_words, values) if chunk_words else [(0, len(record["session"]))]
        pieces = [record["session"][start:end] for start, end in spans]
        starts = [start for start, _ in spans]
        sessions = [
            first_session(tokenizer, piece, echo, record.get("chat") if index == 0 else None)
            for index, piece in enumerate(pieces)
        ]
        written = [(session.ids, session.writes_from, [], []) for session in sessions]
        latest = {(n["person"], n["attribute"]): n["value"] for n in record["notes"] if n["attribute"] is not None}
        for note in record["notes"]:
            if note.get("value_span") is None:
                continue
            index = _piece_of(starts, pieces, note["value_span"])
            session, (ids, _, recalls, keys) = sessions[index], written[index]
            text, offsets = session.text, session.offsets
            first, last = (session.start + at - starts[index] for at in note["value_span"])
            if text[first - 1] != " ":
                raise ValueError(f"a value in the notes does not follow a space: {note['value']!r}")
            final = latest[note["person"], note["attribute"]]
            latest_first = tokenizer(spoken(UNKNOWN if final is None else final), add_special_tokens=False)
            span = [i for i, (begin, end) in enumerate(offsets) if begin < last and end > first - 1]
            keys.append((span[0], (note["person"], note["attribute"])))
            for at, position in enumerate(span):
                if final == note["value"]:
                    recalls.append((position, ids[position], ids[position]))
                else:
                    recalls.append((position, ids[position], latest_first["input_ids"][0] if at == 0 else -100))
        pieces_of.append(written)
        # A value the notes state only in other words has no place to key, so its question skips the match check.
        keyed = {(n["person"], n["attribute"]) for n in record["notes"] if n.get("value_span") is not None}
        for question in record["questions"]:
            asked = question["text"] if mode != "context" else in_context(record["session"], question["text"])
            answer, value_at = reply(question, form)
            for sampled, advantage, sampled_log_probs in [(None, 0.0, None), *policy_rows(question)]:
                ids, offsets, begin, labelled = answer_row(tokenizer, asked, answer if sampled is None else sampled)
                old = [0.0] * len(ids)
                if sampled is None:
                    value = [i for i in labelled[:-1] if offsets[i][1] > begin + value_at]
                    read_rows += [len(questions)] * len(value)
                    read_positions += [i - 1 for i in value]
                    read_targets += [ids[i] for i in value]
                    fact = (question["person"], question["attribute"])
                    if question["kind"] in ("once", "overwritten") and fact in keyed:
                        match_rows.append(len(questions))
                        match_positions.append(value[0] - 1)
                        matched.append((row, fact))
                else:
                    if len(sampled_log_probs) != len(labelled):
                        raise ValueError(
                            f"a sampled reply has {len(sampled_log_probs)} log-probabilities and {len(labelled)} "
                            f"labelled tokens here: {sampled!r}; memory.rollouts keeps only the replies whose tokens "
                            "the chat template renders back"
                        )
                    for i, log_prob in zip(labelled, sampled_log_probs, strict=True):
                        old[i] = log_prob
                labels.append([token if i in labelled else -100 for i, token in enumerate(ids)])
                questions.append(ids)
                episode_of.append(row)
                kinds.append(question["kind"])
                policy.append(sampled is not None)
                advantages.append(advantage)
                old_log_probs.append(old)
        if record.get("asked_chat"):
            ids, mask = reply_mask(tokenizer, record["asked_chat"], CHAT_TOKENS)
            chats.append(ids)
            chat_labels.append([token if inside else -100 for token, inside in zip(ids, mask, strict=True)])
            chat_rows.append(row)
        if record.get("asked_text"):
            text = tokenizer.apply_chat_template([{"role": "user", "content": record["asked_text"]}], tokenize=False)
            ids = tokenizer(text, add_special_tokens=False)["input_ids"][:CHAT_TOKENS]
            start = after_first(ids, user_open)
            chats.append(ids)
            chat_labels.append([-100] * start + ids[start:])
            chat_rows.append(row)
    chunks, recall_targets, recall_latest, key_episodes, stored = [], [], [], [], {}
    for index in range(max(len(pieces) for pieces in pieces_of)):
        rows = [row for row, pieces in enumerate(pieces_of) if len(pieces) > index]
        recall_rows, recall_positions, key_rows, key_positions = [], [], [], []
        for local, row in enumerate(rows):
            _, _, recalls, keys = pieces_of[row][index]
            for position, target, final in recalls:
                recall_rows.append(local)
                recall_positions.append(position)
                recall_targets.append(target)
                recall_latest.append(final)
            for position, fact in keys:
                stored.setdefault((row, fact), []).append(len(key_episodes))
                key_episodes.append(row)
                key_rows.append(local)
                key_positions.append(position)
        notes = [pieces_of[row][index][0] for row in rows]
        lengths = torch.tensor([len(ids) for ids in notes])
        positions = torch.arange(lengths.max())[None]
        writes_from = torch.tensor([pieces_of[row][index][1] for row in rows])
        chunks.append(
            Chunk(
                notes=_pad(notes, 0),
                writes=(positions >= writes_from[:, None]) & (positions < lengths[:, None]),
                lengths=lengths,
                episodes=torch.tensor(rows, dtype=torch.long),
                recall_rows=torch.tensor(recall_rows, dtype=torch.long),
                recall_positions=torch.tensor(recall_positions, dtype=torch.long),
                key_rows=torch.tensor(key_rows, dtype=torch.long),
                key_positions=torch.tensor(key_positions, dtype=torch.long),
            )
        )
    match_targets = [stored[match][-1] for match in matched]
    candidates = (
        torch.tensor(key_episodes, dtype=torch.long)[None] == torch.tensor([row for row, _ in matched])[:, None]
    )
    for at, match in enumerate(matched):
        candidates[at, stored[match][:-1]] = False
    batch = Batch(
        chunks=chunks,
        recall_targets=torch.tensor(recall_targets, dtype=torch.long),
        recall_latest=torch.tensor(recall_latest, dtype=torch.long),
        questions=_pad(questions, 0),
        labels=_pad(labels, -100),
        read_rows=torch.tensor(read_rows, dtype=torch.long),
        read_positions=torch.tensor(read_positions, dtype=torch.long),
        read_targets=torch.tensor(read_targets, dtype=torch.long),
        episode_of=torch.tensor(episode_of, dtype=torch.long),
        kinds=kinds,
        match_rows=torch.tensor(match_rows, dtype=torch.long),
        match_positions=torch.tensor(match_positions, dtype=torch.long),
        match_targets=torch.tensor(match_targets, dtype=torch.long),
        match_candidates=candidates,
        chats=_pad(chats, 0),
        chat_labels=_pad(chat_labels, -100),
        chat_rows=torch.tensor(chat_rows, dtype=torch.long),
        question_content=torch.tensor([after_first(ids, user_open) for ids in questions], dtype=torch.long),
        policy=torch.tensor(policy, dtype=torch.bool),
        advantages=torch.tensor(advantages, dtype=torch.float),
        old_log_probs=_pad(old_log_probs, 0.0, torch.float),
        chat_content=torch.tensor([after_first(ids, user_open) for ids in chats], dtype=torch.long),
    )
    if teacher:
        # The teacher's notes are in its question, but its first session must take the same echo, or a value that
        # opens the notes follows no space there.
        context = build_batch(tokenizer, records, "context", form, echo=echo, chunk_words=chunk_words)
        batch.teacher_questions, batch.teacher_labels = context.questions, context.labels
    return batch
