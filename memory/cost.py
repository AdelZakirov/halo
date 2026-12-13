"""What an earlier conversation costs a later one: written into the memory, against kept as history in the prompt.
For each length of an earlier text (the first words of the longest held-out long session), it times the memory's
write, then a question asked from the memory and the same question asked of the base model with the text before it
(mode `context` of memory.answer), and records the prompt's tokens, the seconds to the first token, the seconds to a 32-token reply,
the peak GPU memory above the model's own, the bytes the step's KV cache holds and the bytes the memory holds.
Medians of --repeats timed runs after one untimed one. Runs in the Halo image on one GPU:
    python -m memory.cost pilgrim008/inkling-2-mini-session-memory --out $RUN_DIR/cost.json
"""

import argparse
import json
import logging
import statistics
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from halo.log import configure_cli_logging
from memory.answer import generate_reply, load, prompt_ids, write
from memory.mini import MODEL, base_model
from memory.people import in_context
from memory.score import resolve_local

logger = logging.getLogger(__name__)

REPLY_TOKENS = 32


def _tensor_bytes(value, seen: set[int] | None = None) -> int:
    """The bytes of every tensor in `value`: a tensor, a list or tuple of them, or an object holding them, such as a
    KV cache."""
    seen = set() if seen is None else seen
    if id(value) in seen:
        return 0
    seen.add(id(value))
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, (list, tuple)):
        return sum(_tensor_bytes(item, seen) for item in value)
    if isinstance(value, dict):
        return sum(_tensor_bytes(item, seen) for item in value.values())
    if hasattr(value, "__dict__"):
        return sum(_tensor_bytes(item, seen) for item in vars(value).values())
    return 0


def _measure(step, repeats: int) -> dict:
    """step() run once untimed, then `repeats` times: the median seconds, the peak GPU memory above what was held
    before, in bytes, and the last run's result."""
    step()
    seconds, peaks, result = [], [], None
    for _ in range(repeats):
        torch.cuda.synchronize()
        held = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        result = step()
        torch.cuda.synchronize()
        seconds.append(time.monotonic() - started)
        peaks.append(torch.cuda.max_memory_allocated() - held)
    return {"seconds": statistics.median(seconds), "peak_bytes": max(peaks), "result": result}


def _answer(model, layer, tokenizer, question: str, memory, device, tokens: int):
    generation = {"max_new_tokens": tokens, "min_new_tokens": tokens, "do_sample": False}
    state, slots, bank = memory if memory is not None else (None, None, None)
    return generate_reply(model, layer, tokenizer, [question], state, device, generation, slots, bank=bank)


def _cost(model, layer, tokenizer, text: str, question: str, device, repeats: int) -> dict:
    """One row: the memory's write of `text` and the question asked from it, against the question asked of the base
    model with `text` before it."""
    written = _measure(lambda: write(model, layer, tokenizer, text, device), repeats)
    memory = written["result"]
    first = _measure(lambda: _answer(model, layer, tokenizer, question, memory, device, 1), repeats)
    reply = _measure(lambda: _answer(model, layer, tokenizer, question, memory, device, REPLY_TOKENS), repeats)
    asked = in_context(text, question)
    with base_model(model):
        first_context = _measure(lambda: _answer(model, layer, tokenizer, asked, None, device, 1), repeats)
        reply_context = _measure(lambda: _answer(model, layer, tokenizer, asked, None, device, REPLY_TOKENS), repeats)
    return {
        "words": len(text.split()),
        "text_tokens": len(tokenizer(text, add_special_tokens=False)["input_ids"]),
        "memory": {
            "write_seconds": written["seconds"],
            "write_peak_bytes": written["peak_bytes"],
            "held_bytes": _tensor_bytes(memory),
            "matrix_and_vector_bytes": _tensor_bytes(memory[:2]),
            "prompt_tokens": len(prompt_ids(tokenizer, question)),
            "first_token_seconds": first["seconds"],
            "reply_seconds": reply["seconds"],
            "reply_peak_bytes": reply["peak_bytes"],
            "kv_cache_bytes": _tensor_bytes(reply["result"].past_key_values),
        },
        "history": {
            "prompt_tokens": len(prompt_ids(tokenizer, asked)),
            "first_token_seconds": first_context["seconds"],
            "reply_seconds": reply_context["seconds"],
            "reply_peak_bytes": reply_context["peak_bytes"],
            "kv_cache_bytes": _tensor_bytes(reply_context["result"].past_key_values),
        },
    }


def main() -> None:
    configure_cli_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", help="a memory.train output directory or its Hugging Face repository")
    parser.add_argument("--data", default="pilgrim008/inkling-2-mini-session-memory-data")
    parser.add_argument("--words", type=int, nargs="+", default=[250, 500, 1000, 2000, 4000, 8000, 12000])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device("cuda")
    sessions = resolve_local(args.data, "dataset") / "memory_key" / "eval-key-long12k.jsonl"
    record = max((json.loads(line) for line in sessions.open()), key=lambda record: len(record["session"].split()))
    question = record["questions"][0]["text"]
    words = record["session"].split()
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model, layer = load(str(resolve_local(args.model, "model")), device)
    rows = []
    for count in [count for count in args.words if count <= len(words)]:
        row = _cost(model, layer, tokenizer, " ".join(words[:count]), question, device, args.repeats)
        rows.append(row)
        logger.info(json.dumps(row))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"model": args.model, "question": question, "reply_tokens": REPLY_TOKENS,
                                        "gpu": torch.cuda.get_device_name(), "rows": rows}, indent=1))  # fmt: skip


if __name__ == "__main__":
    main()
