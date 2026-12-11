"""Checks that a memory run leaves Inkling-2-Mini's ordinary chat as it was: the loss on the replies of held-out
UltraChat conversations (test_sft), and greedy replies to their first questions, for the base model or a run whose
memory is empty or holds an unrelated episode's notes. Compare a run's file with the base model's. Runs in the Halo
image on one GPU:
    python -m memory.regression base --out $RUN_DIR/base.json
    python -m memory.regression <run dir> --out $RUN_DIR/run.json
"""

import argparse
import json
import logging
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

from halo.log import configure_cli_logging
from memory.answer import ask, load, write
from memory.chat import reply_mask
from memory.mini import MODEL, MemoryLayer
from memory.people import build_episode

logger = logging.getLogger(__name__)

CONVERSATIONS = "HuggingFaceH4/ultrachat_200k"
# Pinned, so every run scores the same conversations, and found in a cache that has no ref to the Hub's main.
CONVERSATIONS_REVISION = "8049631c405ae6576f93f445c6b8166f76f5505a"
NOTES_SEED = 777


def held_out_conversations(count: int) -> list[list[dict]]:
    """The messages of the first `count` held-out UltraChat conversations (test_sft)."""
    # The Hub's parquet files, read straight from the cache: the jobs run with the Hub offline.
    folder = Path(
        snapshot_download(
            CONVERSATIONS, repo_type="dataset", revision=CONVERSATIONS_REVISION, allow_patterns=["data/test_sft-*"]
        )
    )
    held_out = load_dataset("parquet", data_files=str(folder / "data" / "test_sft-*.parquet"), split="train")
    return held_out.select(range(count))["messages"]


def unrelated_notes() -> str:
    """The notes of an eval episode that no checked conversation is about."""
    return build_episode(random.Random(NOTES_SEED), 16, "eval").record()["session"]


@torch.no_grad()
def reply_loss(
    model, layer: MemoryLayer | None, ids: list, mask: list, state, device: torch.device, bank=None
) -> tuple:
    """The summed next-token loss over the masked tokens and their count, reading `state` (an empty memory when None)
    and, under a sharp read, sharpening by `bank` (memory.answer.write's)."""
    if layer is not None:
        sharpen = None if state is None else layer.sharpening(bank, torch.zeros(1, dtype=torch.long, device=device))
        layer.begin(state, bank=sharpen)
    tokens = torch.tensor([ids], device=device)
    logits = model(input_ids=tokens).logits[0, :-1].float()
    targets = torch.tensor(mask[1:], device=device)
    losses = F.cross_entropy(logits[targets], tokens[0, 1:][targets], reduction="sum")
    return losses.item(), int(targets.sum())


def main() -> None:
    configure_cli_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", help="a memory.train output directory, or 'base' for the base model")
    parser.add_argument("--conversations", type=int, default=200)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--replies", type=int, default=32, help="first questions answered by greedy generation")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model, layer = load(args.run, device)
    conversations = held_out_conversations(args.conversations)
    notes = unrelated_notes()
    states = {"empty": (None, None)}
    if layer is not None:
        state, slots, bank = write(model, layer, tokenizer, notes, device)
        states["notes"] = (state, bank)
        if slots is not None:
            raise ValueError(f"{args.run} is a hybrid run, and this check reads the delta memory alone")
    summary, replies = {}, []
    for name, (state, bank) in states.items():
        total = count = 0
        for messages in conversations:
            ids, mask = reply_mask(tokenizer, messages, args.max_tokens)
            loss, n = reply_loss(model, layer, ids, mask, state, device, bank)
            total, count = total + loss, count + n
        lengths = []
        for index, messages in enumerate(conversations[: args.replies]):
            reply = ask(model, layer, tokenizer, messages[0]["content"], state, device, args.max_new_tokens, bank=bank)
            lengths.append(len(tokenizer(reply, add_special_tokens=False)["input_ids"]))
            replies.append({"memory": name, "conversation": index, "question": messages[0]["content"], "reply": reply})
        summary[name] = {
            "reply_loss": round(total / count, 4),
            "tokens": count,
            "reply_tokens": sum(lengths) / len(lengths),
        }
        logger.info(f"{name}: {summary[name]}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"config": vars(args) | {"out": str(args.out)}, "summary": summary,
                                    "replies": replies}, indent=1))  # fmt: skip


if __name__ == "__main__":
    main()
