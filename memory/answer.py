"""Answers memory.people questions by greedy generation, as a user of the model would get them, for a run of
memory.mini (its LoRA adapter and memory layer) or for the base Inkling-2-Mini. Mode `memory` writes each episode's
notes into the memory and asks every question in a new conversation that reads it; a hybrid run's notes also write its
vectors, which go where the question's content starts or, for a run that learned to read them in its memory layer,
there (--without leaves one part out). `context` puts the notes before
the question in one message; `none` asks with neither. A reply counts as exact when it is the answer, and as lenient
when it contains the answer (for "unknown", a phrase that says the model does not know), and as settled by
memory.scoring.settles, which also takes a reworded long answer or a part of the answer; for a long answer, such as a
passage, `prefix` and `similarity` grade it word by word. --records reads the episodes (memory.passages) from a file
in place of drawing memory.people ones. Runs in the Halo image on one GPU:
    python -m memory.answer <run dir> memory --facts 16 --episodes 100 --out $RUN_DIR/answers.json
    python -m memory.answer base context --facts 16 --episodes 100 --out $RUN_DIR/base-context.json
"""

import argparse
import json
import logging
import random
from collections import Counter
from dataclasses import fields
from difflib import SequenceMatcher
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoConfig, AutoTokenizer, PreTrainedTokenizerBase

from halo.checkpoint.adapters import MIXED_EXPERT_LORA_PEFT_TYPE, read_adapter_config
from halo.checkpoint.parallel.adapters import restore_adapters
from halo.checkpoint.tools.adapter_stream_merge import resolve_expert_lora_spec
from halo.checkpoint.tools.bf16_conversion import load_model
from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.log import configure_cli_logging
from halo.model_loading.model_preparation import apply_family_patches
from halo.models.attention.gpt_oss_sinks import SinksPolicy
from halo.models.attention.selection import resolve_attn_implementation
from memory.chat import ANSWER_CLOSE, ANSWER_OPEN, USER_OPEN, after_first, first_session
from memory.delta import DeltaMemory
from memory.long_episodes import piece_spans
from memory.mini import (
    MODEL,
    PARTS,
    MemoryLayer,
    install_memory,
    install_mlp_adapters,
    join_banks,
    slot_writes,
    text_model,
    write_slots,
)
from memory.passages import LENGTHS, PASSAGE_KINDS, bucket_of
from memory.people import build_episode, in_context
from memory.scoring import DOES_NOT_KNOW, normal, score, settles, words
from memory.slots import SlotMemory, insert_vectors

logger = logging.getLogger(__name__)

EVAL_SEED = 54321


def set_loop_passes(model: torch.nn.Module, passes: int) -> None:
    """Sets a looped model's pass count, which its forward reads off the config; raises on a model with no loop."""
    configs = {id(c): c for m in model.modules() if hasattr(c := getattr(m, "config", None), "loop_num_passes")}
    if not configs:
        raise ValueError("the model has no loop_num_passes to set")
    for config in configs.values():
        config.loop_num_passes = passes


def load(run: str, device: torch.device, loop_passes: int | None = None) -> tuple[torch.nn.Module, MemoryLayer | None]:
    """The base model, or a run's model with its memory layer: a memory.train output (the base with its LoRA adapter,
    native expert LoRA in Halo's EP layers, or its adapters merged into a saved model), or a run of the earlier loop (the base with an `adapter` folder and
    MLP adapters); with loop_passes, the loop runs that many times, a memory inside it reading on each."""
    # The family patches and the attention a training run loads with (Inkling's relative-logit kernel on CUDA): stock
    # eager attention builds the [tokens, tokens] scores and bias, which a long first session does not fit.
    base_config = AutoConfig.from_pretrained(MODEL)
    attention = apply_family_patches(
        base_config, resolve_attn_implementation(base_config, None, torch.bfloat16, sinks_policy=SinksPolicy.LIVE)
    )
    kwargs = {"device_map": {"": device.index or 0}, "dtype": torch.bfloat16, "attn_implementation": attention}
    run_dir = None if run == "base" else Path(run)
    config = read_adapter_config(str(run_dir), missing_ok=True) if run_dir is not None else None
    if config is not None and config["peft_type"] == MIXED_EXPERT_LORA_PEFT_TYPE:
        model = _load_with_expert_lora(run_dir, config, kwargs)
    elif config is not None:
        model = load_model(str(run_dir), "causal_lm", is_peft=True, **kwargs)
    elif run_dir is not None and (run_dir / "config.json").exists():
        model = load_model(str(run_dir), "causal_lm", **kwargs)
    else:
        model = load_model(MODEL, "causal_lm", **kwargs)
    if loop_passes is not None:
        set_loop_passes(model, loop_passes)
    if run_dir is None:
        return model.eval(), None
    if (run_dir / "adapter").exists():
        model = PeftModel.from_pretrained(model, run_dir / "adapter")
    if (run_dir / "mlp_adapters.pt").exists():
        saved = torch.load(run_dir / "mlp_adapters.pt", map_location=device)
        install_mlp_adapters(model, saved["config"]["mlp_adapter_rank"]).load_state_dict(saved["adapters"])
    layer = None
    if (run_dir / "memory.pt").exists():
        saved = torch.load(run_dir / "memory.pt", map_location=device)
        config = saved["config"]
        weights = saved["memory"]
        if config.get("memory_mode") == "slots":
            raise ValueError(
                f"{run_dir} keeps its memory as vectors alone (memory_mode slots), and memory.answer answers from a "
                "delta memory layer, with or without vectors: score the run with memory.train's evaluation."
            )
        hidden = text_model(model).config.hidden_size
        if config.get("memory_mode") == "hybrid":
            slots = SlotMemory(config["memory_slots"], hidden).to(device)
            slots.load_state_dict(_part(weights, "slots"))
            text_model(model).slot_memory = slots
            weights = _part(weights, "matrix")
        memory = DeltaMemory(
            hidden,
            config["memory_heads"],
            config["key_dim"],
            config["value_dim"],
            config.get("key_shift", False),
            config.get("context_window", 0),
            config.get("tie_query_key", False),
            config.get("gated", False),
            config.get("slot_reading", "input") == "memory_layer",
            tuple(int(index) for index in config.get("vector_layers", "").split(",") if index),
        ).to(device)
        memory.load_state_dict(weights)
        if config.get("gate_held_open", False):
            memory.hold_gate_open()
        # memory.train saves MemoryArguments, whose field is memory_layer; the earlier loop saved it as layer.
        layer = install_memory(
            model,
            config["memory_layer"] if "memory_layer" in config else config["layer"],
            memory,
            config.get("open_adapters_before_memory", False),
            config.get("hard_adapter_gate", False),
            config.get("echo", False),
            config.get("write_chunk_words", 0),
            config.get("memory_bf16", False),
            config.get("gate_open_on_notes", False),
        )
        layer.sharp_read, layer.sharp_read_floor = config.get("sharp_read", 0.0), config.get("sharp_read_floor")
    return model.eval(), layer


def _load_with_expert_lora(run_dir: Path, config: dict, kwargs: dict) -> torch.nn.Module:
    """The base under Halo's EP layers at one rank, which alone carry native expert LoRA, with the run's attention and
    expert adapters restored unmerged, so that a gated run's gate still reaches every adapter."""
    model = load_model(config["base_model_name_or_path"], "causal_lm", revision=config.get("revision"), **kwargs)
    experts = EPConfig(
        1,
        stage_world_size=1,
        nvlink_domain_size=1,
        expert_lora=resolve_expert_lora_spec(config),
        experts_fsdp_managed=True,
    )
    model = apply_ep_layers(model, experts)
    attention = {field.name for field in fields(LoraConfig) if field.init and field.name != "peft_type"}
    model = get_peft_model(model, LoraConfig(**{name: value for name, value in config.items() if name in attention}))
    if restore_adapters(str(run_dir), model, is_cp_mode=False) is None:
        raise ValueError(f"{run_dir} names a mixed adapter in adapter_config.json and holds no adapter file.")
    return model.requires_grad_(False)


def _part(weights: dict, part: str) -> dict:
    """The weights of one part of a hybrid memory's state dict, without the part's prefix."""
    return {name.removeprefix(f"{part}."): value for name, value in weights.items() if name.startswith(f"{part}.")}


def prompt_ids(tokenizer: PreTrainedTokenizerBase, content: str | list[dict]) -> list[int]:
    """The tokens of a second session that asks `content`, one user message or a whole conversation (chat messages,
    a user message last), up to where the model's reply starts."""
    messages = [{"role": "user", "content": content}] if isinstance(content, str) else content
    text = tokenizer.apply_chat_template(messages, tokenize=False) + ANSWER_OPEN
    return tokenizer(text, add_special_tokens=False)["input_ids"]


@torch.no_grad()
def write(
    model,
    layer: MemoryLayer,
    tokenizer: PreTrainedTokenizerBase,
    notes: str,
    device,
    opening: list[dict] | None = None,
    previous: tuple | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, tuple[torch.Tensor, torch.Tensor] | None]:
    """The memory state the notes leave, [1, heads, value_dim, key_dim], for a hybrid memory its vectors [1, slots,
    hidden] (else None), and for a run that reads sharply (sharp_read) the keys and log write strengths its tokens
    wrote (memory.mini.join_banks; else None), written as the run learned to write them (memory.chat.first_session):
    one forward pass, or one per piece of the run's write_chunk_words, each after the pieces before it; the
    conversation `opening`, when there is one, opens the first. `previous`, what an earlier write returned, is written
    over as an earlier piece would be."""
    spans = piece_spans(notes, layer.chunk_words) if layer.chunk_words else [(0, len(notes))]
    pieces = [notes[start:end] for start, end in spans]
    slot_memory = getattr(text_model(model), "slot_memory", None)
    state, slots, bank = previous if previous is not None else (None, None, None)
    keep_bank = layer.sharp_read > 0
    banks = [] if bank is None else [(torch.zeros(1, dtype=torch.long), *bank)]
    for index, piece in enumerate(pieces):
        session = first_session(tokenizer, piece, layer.echo, opening if index == 0 else None)
        ids = torch.tensor([session.ids], device=device)
        writes = torch.arange(ids.shape[1], device=device)[None] >= session.writes_from
        count = 0 if slot_memory is None else slot_memory.slots.shape[0]
        layer.begin(state, writes=slot_writes(writes, count, slots is not None), keep_bank=keep_bank)
        if slot_memory is None:
            model(input_ids=ids, logits_to_keep=1)
        else:
            slots = write_slots(model, ids, torch.tensor([ids.shape[1]], device=device), slots)
        state = layer.written
        if keep_bank:
            banks.append((torch.zeros(1, dtype=torch.long), *layer.bank_written))
    return state, slots, join_banks(banks, 1) if banks else None


def _per_row(tensor: torch.Tensor, questions: int, samples: int) -> torch.Tensor:
    """One tensor per question, or one for all, as one per reply: [questions × samples, ...], question-major."""
    if tensor.shape[0] == 1:
        return tensor.expand(questions * samples, *tensor.shape[1:])
    return tensor.repeat_interleave(samples, 0)


@torch.no_grad()
def generate_reply(
    model,
    layer: MemoryLayer | None,
    tokenizer,
    questions: list[str],
    state,
    device,
    generation: dict,
    slots: torch.Tensor | None = None,
    samples: int = 1,
    bank: tuple[torch.Tensor, torch.Tensor] | None = None,
):
    """generate's output for `samples` replies to each question, rows question-major, under `generation` (its end
    token ANSWER_CLOSE), its sequences the new tokens alone. The questions' prompts must have one length, so that no
    row is padded. Each reads its memory: `state` [questions or 1, heads, value_dim, key_dim] (an empty memory when
    None) and, when given, a hybrid memory's vectors `slots` [questions or 1, count, hidden], read by the memory layer
    of a run that learned to read them there, else put where the question's content starts; `bank`, write's keys and
    log write strengths for each question or one for all, which a sharp read sharpens the queries by."""
    prompts = [prompt_ids(tokenizer, question) for question in questions]
    if len({len(prompt) for prompt in prompts}) != 1:
        raise ValueError(f"generate_reply batches prompts of one length, and these have {[len(p) for p in prompts]}")
    in_layer = slots is not None and layer.memory.vector_read is not None
    if layer is not None:
        sharpen = None
        if state is not None and bank is not None:
            episodes = len(questions) if bank[0].shape[0] > 1 else 1
            rows = torch.arange(len(questions), device=device) % episodes
            sharpen = layer.sharpening(bank, rows.repeat_interleave(samples))
        layer.begin(
            None if state is None else _per_row(state, len(questions), samples),
            vectors=_per_row(slots, len(questions), samples) if in_layer else None,
            bank=sharpen,
        )
    prompt = torch.tensor(prompts, device=device).repeat_interleave(samples, 0)
    generation = {"eos_token_id": tokenizer.convert_tokens_to_ids(ANSWER_CLOSE), **generation}
    if slots is None or in_layer:
        out = model.generate(input_ids=prompt, return_dict_in_generate=True, **generation)
        out.sequences = out.sequences[:, prompt.shape[1] :]
        return out
    user_open = tokenizer(USER_OPEN, add_special_tokens=False)["input_ids"]
    at = torch.tensor([after_first(prompt, user_open) for prompt in prompts], device=device).repeat_interleave(samples)
    embeds = insert_vectors(model.get_input_embeddings()(prompt), at, _per_row(slots, len(questions), samples))
    mask = torch.ones(embeds.shape[:2], dtype=torch.long, device=device)
    # Given embeddings alone, generate returns only the new tokens.
    return model.generate(inputs_embeds=embeds, attention_mask=mask, return_dict_in_generate=True, **generation)


def ask(
    model,
    layer: MemoryLayer | None,
    tokenizer,
    question: str,
    state,
    device,
    max_new_tokens: int,
    slots: torch.Tensor | None = None,
    bank: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> str:
    """The model's greedy reply to the question (generate_reply)."""
    generation = {"max_new_tokens": max_new_tokens, "do_sample": False}
    out = generate_reply(model, layer, tokenizer, [question], state, device, generation, slots, bank=bank)
    return tokenizer.decode(out.sequences[0], skip_special_tokens=True).strip()


def overlap(reply: str, answer: str) -> tuple[float, float]:
    """The share of the answer's words that the reply repeats in order before its first wrong word, and the
    similarity of the two word sequences (difflib's ratio, 1 when they are equal); case and punctuation are ignored."""
    said, wanted = words(reply), words(answer)
    if not wanted:
        return float(not said), float(not said)
    right = next(
        (i for i, (a, b) in enumerate(zip(said, wanted, strict=False)) if a != b), min(len(said), len(wanted))
    )
    return right / len(wanted), SequenceMatcher(None, said, wanted, autojunk=False).ratio()


LENGTH_LABELS = (f"<{LENGTHS[0][0]} words", *(f"{low}-{high} words" for low, high in LENGTHS))


def length_label(answer: str) -> str:
    """The LENGTH_LABELS entry of an answer's word count: a LENGTHS bucket, or the first entry below them all."""
    bucket = bucket_of(len(answer.split()))
    return LENGTH_LABELS[0 if bucket is None else bucket + 1]


def _mean(replies: list[dict], name: str) -> float:
    return round(sum(reply[name] for reply in replies) / len(replies), 4)


def summarize(replies: list[dict]) -> dict:
    """Per kind, in the order the kinds first come: the questions, the mean of exact, lenient, settled, prefix and
    similarity, the share of each kind of miss and, for a passage kind, the means by answer length; then all
    questions'."""
    by_kind = {}
    for reply in replies:
        by_kind.setdefault(reply["kind"], []).append(reply)
    summary = {}
    for kind, asked in by_kind.items():
        summary[kind] = {"questions": len(asked)} | {
            name: _mean(asked, name) for name in ("exact", "lenient", "settled", "prefix", "similarity")
        }
        missed = Counter(reply["miss"] for reply in asked if reply["miss"])
        if missed:
            summary[kind]["misses"] = {label: round(n / len(asked), 4) for label, n in missed.items()}
        if kind in PASSAGE_KINDS:
            by_length = {}
            for reply in asked:
                by_length.setdefault(length_label(reply["answer"]), []).append(reply)
            summary[kind]["by_length"] = {
                label: {"questions": len(group), "similarity": _mean(group, "similarity"),
                        "prefix": _mean(group, "prefix")}
                for label, group in sorted(by_length.items(), key=lambda item: LENGTH_LABELS.index(item[0]))
            }  # fmt: skip
    summary["all"] = {
        "questions": len(replies),
        "exact": _mean(replies, "exact"),
        "lenient": _mean(replies, "lenient"),
        "settled": _mean(replies, "settled"),
    }
    return summary


def miss(reply: str, question: dict, notes: list[dict]) -> str | None:
    """What a wrong reply holds: an earlier value the notes gave this person's attribute (`earlier`), another person's
    value of the attribute (`other_person`), a refusal (`unknown`) or anything else (`other`); None when it is right."""
    if score(reply, question["answer"])[1]:
        return None
    said = normal(reply)
    stated = [note for note in notes if note["attribute"] == question["attribute"] and note.get("value")]
    own = {normal(note["value"]) for note in stated if note["person"] == question["person"]}
    if any(value in said for value in own - {normal(question["answer"])}):
        return "earlier"
    if any(normal(note["value"]) in said for note in stated if note["person"] != question["person"]):
        return "other_person"
    return "unknown" if DOES_NOT_KNOW.search(said) else "other"


def answer_episodes(
    model: torch.nn.Module,
    layer: MemoryLayer | None,
    tokenizer: PreTrainedTokenizerBase,
    episodes: list[dict],
    mode: str,
    device: torch.device,
    max_new_tokens: int,
    without: str | None = None,
) -> list[dict]:
    """Every question of the episodes with its greedy reply and grades: in mode `memory` each episode's first session
    is written into the memory first, in `context` it goes before the question, in `none` the question goes alone."""
    replies = []
    for index, record in enumerate(episodes):
        state, slots, bank = (
            write(model, layer, tokenizer, record["session"], device, record.get("chat"))
            if mode == "memory"
            else (None, None, None)
        )
        if without == "matrix":
            state = None
        if without == "slots":
            slots = None
        for question in record["questions"]:
            content = question["text"] if mode != "context" else in_context(record["session"], question["text"])
            reply = ask(model, layer, tokenizer, content, state, device, max_new_tokens, slots, bank)
            exact, lenient = score(reply, question["answer"])
            prefix, similarity = overlap(reply, question["answer"])
            replies.append(question | {"episode": index, "reply": reply, "exact": exact, "lenient": lenient,
                                       "settled": settles(reply, question["answer"]),
                                       "prefix": prefix, "similarity": similarity,
                                       "miss": miss(reply, question, record["notes"])})  # fmt: skip
        if (index + 1) % 10 == 0:
            logger.info(f"{index + 1} of {len(episodes)} episodes")
    return replies


def main() -> None:
    configure_cli_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", help="a memory.mini output directory, or 'base' for the base model")
    parser.add_argument("mode", choices=["memory", "none", "context"])
    parser.add_argument("--facts", type=int, default=16)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--split", choices=["train", "eval"], default="eval")
    parser.add_argument("--seed", type=int, default=EVAL_SEED, help="draws the episodes")
    parser.add_argument("--records", type=Path, help="a jsonl of episodes to ask, its first --episodes lines")
    parser.add_argument("--max-new-tokens", type=int, default=32, help="a model that reasons aloud needs more")
    parser.add_argument(
        "--without",
        choices=PARTS,
        help="a hybrid memory's part its questions go without, the notes still writing both",
    )
    parser.add_argument(
        "--chunk-words",
        type=int,
        help="write the notes in pieces of at most this many words (memory.long_episodes.piece_spans), in place of "
        "the run's write_chunk_words; 0 writes them in one forward",
    )
    parser.add_argument("--loop-passes", type=int, help="the times the loop runs, in place of the model's own")
    parser.add_argument(
        "--sharp-read",
        type=float,
        help="read under each query's mix of the written keys at this temperature (memory.mini.sharpen_queries), in "
        "place of the run's sharp_read; 0 reads plainly",
    )
    parser.add_argument(
        "--sharp-read-floor",
        type=float,
        help="the score of keeping the query itself in the sharp read's mix, in place of the run's sharp_read_floor",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model, layer = load(args.run, device, args.loop_passes)
    if args.mode == "memory" and layer is None:
        raise ValueError(f"{args.run} has no memory.pt: mode memory needs a trained memory layer")
    if args.chunk_words is not None and layer is not None:
        layer.chunk_words = args.chunk_words
    if args.sharp_read is not None and layer is not None:
        layer.sharp_read = args.sharp_read
    if args.sharp_read_floor is not None and layer is not None:
        layer.sharp_read_floor = args.sharp_read_floor
    if args.without is not None and getattr(text_model(model), "slot_memory", None) is None:
        raise ValueError(f"--without leaves out one part of a hybrid memory, and {args.run} is not a hybrid run")
    if args.records is not None:
        episodes = [json.loads(line) for line in args.records.read_text().splitlines()[: args.episodes]]
    else:
        rng = random.Random(f"{args.seed}-{args.facts}")
        episodes = [build_episode(rng, args.facts, args.split).record() for _ in range(args.episodes)]
    replies = answer_episodes(model, layer, tokenizer, episodes, args.mode, device, args.max_new_tokens, args.without)
    summary = summarize(replies)
    logger.info(json.dumps(summary))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    config = {name: str(value) if isinstance(value, Path) else value for name, value in vars(args).items()}
    args.out.write_text(json.dumps({"config": config, "summary": summary, "replies": replies}, indent=1))


if __name__ == "__main__":
    main()
