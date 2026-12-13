#!/usr/bin/env python
"""Where a gated memory run's gate opens on kinds of text it never trained on, and how far the run moves the model
there. Per kind (Halo's code, its English agent docs, the Russian project docs, held-out UltraChat conversations and
memory notes): the mean gate and the share of gates above one half, and the run's next-token loss beside the base
model's, with an empty memory and with an unrelated episode's notes in it, and with an empty memory and the adapters
taking the gate rounded to 0 or 1 (`hard`) or closed at every token (`shut`); and the tokens whose gate opened most
often with an empty memory. With --gate_thresholds, per gate above which a hard gate opens the adapters, the loss
on each kind and the run's eval episodes (memory.mini.evaluate). Runs in the Halo image on one GPU, given any recipe
with the run's LoRA settings (the memory settings come from the run's memory.pt). For an ungated run, or
--gate_run=base, it gives the loss alone with an empty memory, the model loaded as memory.answer loads it:
    python -m memory.gate_check <recipe> --gate_run=<run>/output --gate_report=$RUN_DIR/gates.json \
        --output_dir=$RUN_DIR/output
"""

import json
import logging
import random
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
from trl import SFTConfig

from halo.checkpoint.parallel.adapters import restore_adapters
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from halo.configs.sft import SFTScriptArguments
from halo.entrypoints.script import parse_script_args, with_distributed_teardown
from memory.answer import load, write
from memory.mini import MODEL, MemoryArguments, MemoryLayer, base_model, evaluate
from memory.people import build_episode
from memory.regression import NOTES_SEED, held_out_conversations, unrelated_notes
from memory.train import build_trainer

logger = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[1]
SOURCES = {"code": "halo/**/*.py", "english": "agent-docs/**/*.md", "russian": "docs/*.md"}


@dataclass
class GateCheckArguments:
    gate_run: str = field(
        default="", metadata={"help": "a memory.train output directory, or base for the stock model"}
    )
    gate_report: str = field(default="", metadata={"help": "the JSON file the report is written to"})
    gate_texts: int = field(default=32, metadata={"help": "texts of each kind"})
    gate_text_tokens: int = field(
        default=512, metadata={"help": "tokens each text is cut to, its chat template's included"}
    )
    gate_thresholds: str = field(
        default="",
        metadata={"help": "comma-separated gates above which a hard gate opens the adapters, each scored on its own"},
    )


def sample_texts(pattern: str, count: int, chars: int, root: Path = REPO) -> list[str]:
    """`count` pieces spread evenly over the files matching `pattern` under root, cut into pieces of `chars`
    characters (a file's last piece shorter), in sorted order."""
    texts = [path.read_text() for path in sorted(root.glob(pattern))]
    pieces = [text[start : start + chars] for text in texts for start in range(0, len(text), chars)]
    if len(pieces) < count:
        raise ValueError(f"{pattern} under {root} cuts into {len(pieces)} pieces, and {count} were asked for")
    return [pieces[index * len(pieces) // count] for index in range(count)]


def _templated(tokenizer, messages: list[dict], tokens: int) -> list[int]:
    text = tokenizer.apply_chat_template(messages, tokenize=False)
    return tokenizer(text, add_special_tokens=False)["input_ids"][:tokens]


def _user_turn(tokenizer, text: str, tokens: int) -> list[int]:
    return _templated(tokenizer, [{"role": "user", "content": text}], tokens)


def texts_by_kind(tokenizer, count: int, tokens: int) -> dict[str, list[list[int]]]:
    """`count` token sequences of each kind, at most `tokens` long: a file's text or an episode's notes as a user's
    turn, and a held-out conversation as itself."""
    chars = tokens * 8  # more characters than `tokens` tokens of any of these texts take
    kinds = {
        kind: [_user_turn(tokenizer, text, tokens) for text in sample_texts(pattern, count, chars)]
        for kind, pattern in SOURCES.items()
    }
    kinds["chat"] = [_templated(tokenizer, messages, tokens) for messages in held_out_conversations(count)]
    rng = random.Random(NOTES_SEED + 1)
    kinds["notes"] = [
        _user_turn(tokenizer, build_episode(rng, 16, "eval").record()["session"], tokens) for _ in range(count)
    ]
    return kinds


@contextmanager
def _hard_gate(layer: MemoryLayer, threshold: float = 0.5):
    """The adapters take the gate as 1 above threshold and 0 below it."""
    adapter_gate = layer.adapter_gate
    saved = adapter_gate.hard, adapter_gate.threshold
    adapter_gate.hard, adapter_gate.threshold = True, threshold
    try:
        yield
    finally:
        adapter_gate.hard, adapter_gate.threshold = saved


@contextmanager
def _shut_adapters(layer: MemoryLayer):
    """The adapters take a closed gate at every token, so wherever the gate reaches the model runs its base weights."""
    adapter_gate = layer.adapter_gate
    set_gate = adapter_gate.set
    adapter_gate.set = lambda gate: set_gate(torch.zeros_like(gate))
    try:
        yield
    finally:
        del adapter_gate.set


@torch.no_grad()
def _loss(model, ids: list[int], device) -> float:
    """The summed next-token loss over the sequence."""
    tokens = torch.tensor([ids], device=device)
    logits = model(input_ids=tokens).logits[0, :-1].float()
    return F.cross_entropy(logits, tokens[0, 1:], reduction="sum").item()


def _measure(model, layer: MemoryLayer, ids: list[int], memory, device) -> tuple[float, int, torch.Tensor]:
    """The summed next-token loss over the sequence, the number of predicted tokens, and the gate of every memory call
    at every token, [calls, tokens], reading `memory`: the state, the vectors and the bank a sharp read sharpens by
    (memory.answer.write's; each None for none)."""
    state, vectors, bank = (None, None, None) if memory is None else memory
    sharpen = None if state is None else layer.sharpening(bank, torch.zeros(1, dtype=torch.long, device=device))
    layer.begin(state, keep_gates=True, vectors=vectors, bank=sharpen)
    loss = _loss(model, ids, device)
    return loss, len(ids) - 1, torch.stack(layer.gates)[:, 0].float().cpu()


def _stock_losses(check: GateCheckArguments) -> dict:
    device = torch.device("cuda")
    model, layer = load(check.gate_run, device)
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    if layer is not None:
        layer.begin(None)
    summary = {}
    for kind, texts in texts_by_kind(tokenizer, check.gate_texts, check.gate_text_tokens).items():
        total = sum(_loss(model, ids, device) for ids in texts)
        count = sum(len(ids) - 1 for ids in texts)
        summary[kind] = {"texts": len(texts), "tokens": count, "loss_empty": round(total / count, 4)}
        logger.info(f"{kind}: {summary[kind]}")
    return summary


def _write_report(check: GateCheckArguments, summary: dict) -> None:
    report = Path(check.gate_report)
    report.parent.mkdir(parents=True, exist_ok=True)
    config = {"run": check.gate_run, "texts": check.gate_texts, "text_tokens": check.gate_text_tokens}
    report.write_text(json.dumps({"config": config, "summary": summary}, indent=1))


def main() -> None:
    args, memory_args, sft_config, model_config, dist_args, check = parse_script_args(
        SFTScriptArguments, MemoryArguments, SFTConfig, ModelArguments, ParallelismArguments, GateCheckArguments
    )
    if not check.gate_run or not check.gate_report:
        raise ValueError("gate_check needs --gate_run (a run's output directory) and --gate_report (a JSON path)")
    run = Path(check.gate_run)
    saved = None if check.gate_run == "base" else torch.load(run / "memory.pt", map_location="cpu")
    if saved is None or not saved["config"].get("gated", False):
        _write_report(check, _stock_losses(check))
        return
    # The check runs on one GPU, whatever replicas the run trained with.
    memory_args = replace(MemoryArguments(**saved["config"]), replicas=1, replica_rank=0, replica_port=0)
    trainer, tokenizer, _ = build_trainer(args, memory_args, sft_config, model_config, dist_args)
    memory_model, model, device = trainer.memory_model, trainer.model, trainer.args.device
    with memory_model.bare_layers():
        if restore_adapters(str(run), model, is_cp_mode=False) is None:
            raise ValueError(f"{run} holds no adapter file: point gate_run at the run's output directory")
    missing, unexpected = memory_model.memory.load_state_dict(saved["memory"], strict=False)
    # found.weight may be absent: its initial zero adds nothing to the gate.
    if unexpected or set(missing) - {"found.weight"}:
        raise ValueError(f"memory.pt does not fit the run's memory: missing {missing}, unexpected {unexpected}")
    model.eval()
    layer = memory_model.layer_memory
    notes = write(model, layer, tokenizer, unrelated_notes(), device)
    if notes[1] is not None and layer.memory.vector_read is None:
        raise ValueError(
            f"{check.gate_run} reads its vectors as input embeddings, and this check reads only what the memory layer "
            "holds: it checks a hybrid run that reads them in the memory layer (slot_reading memory_layer)"
        )
    states = {"empty": (None, None, None), "notes": notes}
    summary = {}
    kinds = texts_by_kind(tokenizer, check.gate_texts, check.gate_text_tokens)
    for kind, texts in kinds.items():
        losses, gates, count = (
            {"base": 0.0, "hard": 0.0, "shut": 0.0, **dict.fromkeys(states, 0.0)},
            {name: [] for name in states},
            0,
        )
        opened, seen = Counter(), Counter()
        for ids in texts:
            with base_model(model):
                loss, predicted, _ = _measure(model, layer, ids, None, device)
            losses["base"], count = losses["base"] + loss, count + predicted
            with _hard_gate(layer):
                losses["hard"] += _measure(model, layer, ids, None, device)[0]
            with _shut_adapters(layer):
                losses["shut"] += _measure(model, layer, ids, None, device)[0]
            for name, state in states.items():
                loss, _, gate = _measure(model, layer, ids, state, device)
                losses[name] += loss
                gates[name].append(gate.flatten())
                if state[0] is None:
                    seen.update(ids)
                    opens = (gate > 0.5).any(0).tolist()
                    opened.update(token for token, open in zip(ids, opens, strict=True) if open)
        summary[kind] = {"texts": len(texts), "tokens": count}
        summary[kind]["open_tokens"] = [
            [tokenizer.decode([token]), times, seen[token]] for token, times in opened.most_common(8)
        ]
        summary[kind] |= {f"loss_{name}": round(total / count, 4) for name, total in losses.items()}
        for name, values in gates.items():
            values = torch.cat(values)
            summary[kind] |= {f"gate_{name}": round(values.mean().item(), 4),
                              f"open_{name}": round((values > 0.5).float().mean().item(), 4)}  # fmt: skip
        logger.info(f"{kind}: {summary[kind]}")
    for threshold in (float(value) for value in check.gate_thresholds.split(",") if value):
        scores = {}
        with _hard_gate(layer, threshold):
            for kind, texts in kinds.items():
                measured = [_measure(model, layer, ids, None, device) for ids in texts]
                values = torch.cat([gate.flatten() for _, _, gate in measured])
                scores[kind] = {"loss": round(sum(loss for loss, _, _ in measured) / summary[kind]["tokens"], 4),
                                "open": round((values > threshold).float().mean().item(), 4)}  # fmt: skip
            batch_size = sft_config.per_device_train_batch_size
            scores["eval"] = evaluate(memory_model, tokenizer, memory_args, batch_size, device)
        model.eval()
        summary[f"threshold_{threshold}"] = scores
        logger.info(f"threshold {threshold}: {scores}")
    _write_report(check, summary)


if __name__ == "__main__":
    with_distributed_teardown(main)()
