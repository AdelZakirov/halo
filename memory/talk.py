"""A chat with a memory.train run that remembers earlier conversations through its memory alone. Each conversation is
a day: the model answers as in any chat, reading what the days before left in its memory; `/new` writes the day
(--form) into the memory (memory.answer.write, over what the days before wrote) and forgets its text, so that the next
day starts with an empty context. `/base <question>` asks the base model, which has no memory, the same question, and
`/history <question>` asks it with every earlier day's conversation before the question, as a chat that kept its
history would. The model was trained on one written conversation and then single questions, each in a conversation
of its own; days written one after another are beyond that. A --script plays the days instead of the keyboard:
{"days": [{"title": ..., "turns": [...], "each": false, "base": false, "history": false}]}, `each` asking every turn
in a conversation of its own, a turn its text or {"text": ..., "base": ..., "history": ...}. --log keeps every event
with its time, the tokens of each reply as they came, for a recording. Runs in the Halo image on one GPU:
    python -m memory.talk pilgrim008/inkling-2-mini-session-memory
    python -m memory.talk pilgrim008/inkling-2-mini-session-memory --script days.json --log $RUN_DIR/talk.jsonl
"""

import argparse
import json
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer, TextStreamer

from halo.log import configure_cli_logging
from memory.answer import generate_reply, load, prompt_ids, write
from memory.mini import MODEL, base_model

FORMS = ("chat", "user", "notes")


def _out(text: str) -> None:
    """Writes to the terminal at once: a chat shows each piece of a reply as it comes."""
    sys.stdout.write(text)
    sys.stdout.flush()


class _Reply(TextStreamer):
    """Prints a reply as generate makes it and hands each piece of text, with its time, to `log`."""

    def __init__(self, tokenizer, log):
        super().__init__(tokenizer, skip_prompt=True, skip_special_tokens=True)
        self.log, self.text, self.started, self.first = log, "", time.monotonic(), None

    def on_finalized_text(self, text: str, stream_end: bool = False) -> None:
        if text:
            if self.first is None:
                self.first = time.monotonic() - self.started
            _out(text)
            self.text += text
            self.log("token", text=text)
        if stream_end:
            _out("\n")


class Talk:
    """The days so far: the memory they wrote, the conversation under way and the transcript of the day."""

    def __init__(self, model, layer, tokenizer, device, max_new_tokens: int, form: str, log_path: Path | None):
        self.model, self.layer, self.tokenizer, self.device = model, layer, tokenizer, device
        self.max_new_tokens, self.form = max_new_tokens, form
        self.log_file = log_path.open("w") if log_path is not None else None
        self.start = time.monotonic()
        self.memory, self.days, self.messages, self.transcript = None, 1, [], []
        self.day_messages, self.history = [], []  # the day's messages and every earlier day's, for /history alone

    def log(self, kind: str, **fields) -> None:
        if self.log_file is not None:
            event = {"t": round(time.monotonic() - self.start, 3), "kind": kind, **fields}
            self.log_file.write(json.dumps(event) + "\n")
            self.log_file.flush()

    def reply(self, messages: list[dict], memory, base: bool = False) -> str:
        """The greedy reply to the conversation `messages`, printed as it comes; logs how many tokens the prompt held
        and the seconds to the reply's first text."""
        streamer = _Reply(self.tokenizer, self.log)
        generation = {"max_new_tokens": self.max_new_tokens, "do_sample": False, "streamer": streamer}
        state, slots, bank = memory if memory is not None else (None, None, None)
        with base_model(self.model) if base else nullcontext():
            generate_reply(self.model, self.layer, self.tokenizer, [messages], state, self.device, generation, slots,
                           bank=bank)  # fmt: skip
        tokens = len(prompt_ids(self.tokenizer, messages))
        first = streamer.first or 0.0
        _out(f"  [read {tokens} prompt tokens{' and the memory' if memory is not None else ''}; first word after "
             f"{first:.2f} s]\n")  # fmt: skip
        self.log("read", tokens=tokens, memory=memory is not None, first=round(first, 3))
        return streamer.text.strip()

    def say(self, text: str, alone: bool = False) -> str:
        """The model's reply to `text`, in the conversation under way or, `alone`, in a conversation of its own."""
        self.log("user", text=text)
        asked = [{"role": "user", "content": text}]
        messages = asked if alone else [*self.messages, *asked]
        _out("model> ")
        self.log("model")
        said = self.reply(messages, self.memory)
        if not alone:
            self.messages = [*messages, {"role": "assistant", "content": said}]
        self.transcript += {"chat": [f"User: {text}", f"Assistant: {said}"], "user": [f"User: {text}"],
                            "notes": [text]}[self.form]  # fmt: skip
        self.day_messages += [*asked, {"role": "assistant", "content": said}]
        return said

    def ask_base(self, text: str) -> str:
        """The base model's reply to `text` alone: it has no memory."""
        self.log("user", text=text, base=True)
        _out("base model, no memory> ")
        self.log("base")
        return self.reply([{"role": "user", "content": text}], None, base=True)

    def ask_history(self, text: str) -> str:
        """The base model's reply to `text` after every earlier day's conversation, as a chat that kept them."""
        self.log("user", text=text, history=True)
        _out("base model, whole chat history in its prompt> ")
        self.log("history")
        return self.reply([*self.history, {"role": "user", "content": text}], None, base=True)

    def new_day(self, title: str | None = None) -> None:
        """Writes the day's transcript into the memory and starts the next day with an empty context."""
        if self.transcript:
            notes = ("\n" if self.form == "notes" else "\n\n").join(self.transcript)
            self.history += self.day_messages
            started = time.monotonic()
            self.memory = write(self.model, self.layer, self.tokenizer, notes, self.device, previous=self.memory)
            torch.cuda.synchronize()
            seconds = time.monotonic() - started
            words = len(notes.split())
            size = _size(*self.memory)
            _out(f"[memory] wrote day {self.days} ({words} words) in {seconds:.2f} s; its text is gone. The memory "
                 f"holds {size}.\n")  # fmt: skip
            self.log("write", day=self.days, words=words, seconds=round(seconds, 3), size=size)
        self.days += 1
        self.messages, self.transcript, self.day_messages = [], [], []
        title = title or f"Day {self.days}"
        _out(f"\n=== {title}: a new conversation, nothing of the earlier ones in its context ===\n")
        self.log("day", title=title)


def _size(state: torch.Tensor, slots: torch.Tensor | None, bank: tuple[torch.Tensor, torch.Tensor] | None) -> str:
    """What a memory holds: its matrices, its vectors and the key each written token left for a sharp read."""
    heads, value_dim, key_dim = state.shape[1:]
    parts = [f"{heads} matrices of {value_dim} x {key_dim}"]
    if slots is not None:
        parts.append(f"{slots.shape[1]} vectors")
    if bank is not None:
        tokens, heads, key_dim = bank[0].shape[1:]
        parts.append(f"a key of {heads} x {key_dim} for each of the {tokens} tokens written")
    tensors = [state, slots, *(bank or ())]
    megabytes = sum(tensor.numel() * tensor.element_size() for tensor in tensors if tensor is not None) / 2**20
    return f"{', '.join(parts)}: {megabytes:.1f} MB"


def _warm(model, layer, tokenizer, device) -> None:
    """One write and one short reply before the chat, so that no kernel compiles inside a timed step."""
    memory = write(model, layer, tokenizer, "User: I keep my bike in the blue shed.", device)
    generation = {"max_new_tokens": 4, "do_sample": False}
    generate_reply(model, layer, tokenizer, ["Where is my bike?"], memory[0], device, generation, memory[1],
                   bank=memory[2])  # fmt: skip
    with base_model(model):
        generate_reply(model, layer, tokenizer, ["Where is my bike?"], None, device, generation)


def _play(talk: Talk, script: dict) -> None:
    for index, day in enumerate(script["days"]):
        if index:
            talk.new_day(day.get("title"))
        else:
            _out(f"=== {day.get('title', 'Day 1')} ===\n")
            talk.log("day", title=day.get("title", "Day 1"))
        for turn in day["turns"]:
            turn = {"text": turn} if isinstance(turn, str) else turn
            _out(f"you> {turn['text']}\n")
            talk.say(turn["text"], alone=day.get("each", False))
            if turn.get("base", day.get("base", False)):
                talk.ask_base(turn["text"])
            if turn.get("history", day.get("history", False)):
                talk.ask_history(turn["text"])


def _keyboard(talk: Talk) -> None:
    _out("=== Day 1 === (/new ends the day and writes it into the memory, /base <question> asks the base model, "
         "/history <question> asks it with the earlier days in its prompt, /quit leaves)\nyou> ")  # fmt: skip
    talk.log("day", title="Day 1")
    for line in sys.stdin:
        line = line.strip()
        if line in ("/quit", "/exit"):
            break
        if line == "/new":
            talk.new_day()
        elif line.startswith("/base "):
            talk.ask_base(line.removeprefix("/base "))
        elif line.startswith("/history "):
            talk.ask_history(line.removeprefix("/history "))
        elif line:
            talk.say(line)
        _out("you> ")


def main() -> None:
    configure_cli_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", help="a memory.train output directory or its Hugging Face repository")
    parser.add_argument("--script", type=Path, help="days to play in place of the keyboard")
    parser.add_argument("--log", type=Path, help="a jsonl of every event and its time")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--form", choices=FORMS, default="chat",
                        help="what of a day the memory writes: the conversation (User: and Assistant: turns), the "
                        "user's turns, or the user's messages alone as lines of notes")  # fmt: skip
    args = parser.parse_args()
    device = torch.device("cuda")
    run = args.model if Path(args.model).is_dir() else snapshot_download(args.model)
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model, layer = load(run, device)
    if layer is None:
        parser.error(f"{args.model} has no memory layer (memory.pt)")
    _warm(model, layer, tokenizer, device)
    talk = Talk(model, layer, tokenizer, device, args.max_new_tokens, args.form, args.log)
    if args.script is not None:
        _play(talk, json.loads(args.script.read_text()))
    else:
        _keyboard(talk)


if __name__ == "__main__":
    main()
