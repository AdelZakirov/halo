"""Scores a model on the held-out memory sets by greedy generation: for each set, the share of questions whose reply
memory.scoring.settles, by kind, then the same over every question of every set. A trained run (a local memory.train
output or its Hugging Face repository) writes each episode's first session into its memory and is asked in a new
conversation; the base model, which has no memory, is asked the same questions alone, or with --context after the
first session. Runs in the Halo image on one GPU:
    python -m memory.score pilgrim008/inkling-2-mini-session-memory --out /tmp/memory-score
    python -m memory.score base --out /tmp/memory-score-base
"""

import argparse
import json
import logging
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

from halo.log import configure_cli_logging
from memory.answer import answer_episodes, load, summarize
from memory.mini import MODEL

logger = logging.getLogger(__name__)

SETS = tuple(
    f"eval-key-{texts}{writer}" for texts in ("written", "ultrachat", "domain", "long12k") for writer in ("", "-gpt4o")
)
# Each set's folder in the dataset repository; eval-persona (first-person chats) is scored on request only.
FOLDERS = dict.fromkeys(SETS, "memory_key") | {"eval-persona": "memory_persona"}


def resolve_local(name: str, repo_type: str) -> Path:
    """A local directory as it is, or a Hugging Face repository's snapshot."""
    path = Path(name)
    return path if path.is_dir() else Path(snapshot_download(name, repo_type=repo_type))


def main() -> None:
    configure_cli_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", help="'base', a memory.train output directory, or its Hugging Face repository")
    parser.add_argument("--data", default="pilgrim008/inkling-2-mini-session-memory-data",
                        help="the dataset repository, or a local copy of it")  # fmt: skip
    parser.add_argument("--sets", nargs="+", choices=tuple(FOLDERS), default=SETS)
    parser.add_argument("--episodes", type=int, default=144, help="the first episodes of each set")
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--context", action="store_true",
                        help="put each episode's first session before the question instead (the base model only)")  # fmt: skip
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device("cuda")
    data = resolve_local(args.data, "dataset")
    run = args.model if args.model == "base" else str(resolve_local(args.model, "model"))
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model, layer = load(run, device)
    if args.context and layer is not None:
        parser.error("--context scores the base model, which has no memory")
    mode = "context" if args.context else "none" if layer is None else "memory"
    args.out.mkdir(parents=True, exist_ok=True)
    every, by_set = [], {}
    for name in args.sets:
        lines = (data / FOLDERS[name] / f"{name}.jsonl").read_text().splitlines()[: args.episodes]
        replies = answer_episodes(model, layer, tokenizer, [json.loads(line) for line in lines], mode, device,
                                  args.max_new_tokens)  # fmt: skip
        by_set[name] = summarize(replies)
        (args.out / f"{name}.json").write_text(json.dumps({"summary": by_set[name], "replies": replies}, indent=1))
        logger.info(f"{name}: {json.dumps(by_set[name]['all'])}")
        every += replies
    summary = {"model": args.model, "mode": mode, "sets": by_set, "all": summarize(every)}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    logger.info(json.dumps({kind: value["settled"] for kind, value in summary["all"].items()}))


if __name__ == "__main__":
    main()
