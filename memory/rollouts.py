"""Samples a memory run's replies for offline GRPO: writes each episode's notes into the memory as memory.answer does,
then samples --samples replies to each question at temperature 1, the run's own distribution, each at most twice the
answer's tokens and 8 more, and keeps with each reply its reward (memory.scoring.reward) and the log-probability of
each of its tokens. A reply is kept only when it ends within its limit and the chat template renders it back as the
tokens sampled, so that memory.chat labels exactly those tokens. Generation is bound by its per-token overhead, not by
its batch, so the questions of --block episodes whose prompts have one length are sampled together, those with like
limits in one call, each row reading its own episode's memory. One JSON line per episode, the episode with `samples`
on each question; memory.train trains on such a file with the clipped policy loss. Runs in the Halo image on one GPU:
    python -m memory.rollouts <run dir> --records train.jsonl --start 0 --episodes 500 --out $RUN_DIR/rollouts-0.jsonl
"""

import argparse
import json
import logging
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoTokenizer

from halo.log import configure_cli_logging
from memory.answer import generate_reply, load, prompt_ids, write
from memory.chat import ANSWER_CLOSE, answer_row
from memory.mini import MODEL, join_banks
from memory.scoring import reward
from memory.self_study import STUDY_KIND

logger = logging.getLogger(__name__)


def sample_group(model, layer, tokenizer, questions: list[str], states, slots, device, samples: int,
                 limits: list[int], tally: Counter, bank=None) -> list[list[dict]]:  # fmt: skip
    """The kept samples of each question, whose prompts have one length, each reading its own row of `states`,
    `slots` and, under a sharp read, `bank`: per question its replies, each with the log-probability of each of its
    tokens, the end token's last, within that question's limit of new tokens; counts in `tally` the replies left
    out."""
    end = tokenizer.convert_tokens_to_ids(ANSWER_CLOSE)
    generation = {"max_new_tokens": max(limits), "do_sample": True, "temperature": 1.0, "top_k": 0, "top_p": 1.0,
                  "output_logits": True, "pad_token_id": end}  # fmt: skip
    out = generate_reply(model, layer, tokenizer, questions, states, device, generation, slots, samples, bank)
    # Step by step: the whole [rows, steps, vocab] at once in fp32 runs to tens of GB.
    picked = torch.stack([
        step.float().log_softmax(-1).gather(-1, out.sequences[:, at, None]).squeeze(-1)
        for at, step in enumerate(out.logits)
    ], 1)  # fmt: skip
    kept = [[] for _ in questions]
    for row, tokens in enumerate(out.sequences.tolist()):
        index = row // samples
        tokens = tokens[: limits[index]]
        if end not in tokens:
            tally["unfinished"] += 1
            continue
        length = tokens.index(end) + 1
        said = tokenizer.decode(tokens[: length - 1])
        ids, _, _, labelled = answer_row(tokenizer, questions[index], said)
        if [ids[i] for i in labelled] != tokens[:length]:
            tally["retokenized"] += 1
            continue
        kept[index].append({"reply": said, "old_log_probs": picked[row, :length].tolist()})
    return kept


def main() -> None:
    configure_cli_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", help="a memory.train output directory with memory.pt")
    parser.add_argument("--records", type=Path, required=True, help="a jsonl of episodes")
    parser.add_argument("--start", type=int, default=0, help="the first episode, counted from 0")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--samples", type=int, default=8, help="replies sampled per question")
    parser.add_argument("--max-new-tokens", type=int, default=96, help="the most tokens of any reply")
    parser.add_argument("--block", type=int, default=128, help="episodes whose questions are sampled together")
    parser.add_argument("--rows", type=int, default=128, help="the most replies one generation call samples")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model, layer = load(args.run, device)
    if layer is None:
        raise ValueError(f"{args.run} has no memory.pt: rollouts sample a memory run's replies")
    lines = args.records.read_text().splitlines()[args.start : args.start + args.episodes]
    # A study text's answers are a teacher's, and no reward grades them.
    records = [
        record for record in map(json.loads, lines) if all(q["kind"] != STUDY_KIND for q in record["questions"])
    ]
    tally, rewards = Counter({"study_episodes": len(lines) - len(records)}), []
    per_call = max(1, args.rows // args.samples)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as out:
        for first in range(0, len(records), args.block):
            block = records[first : first + args.block]
            written = [
                write(model, layer, tokenizer, record["session"], device, record.get("chat")) for record in block
            ]
            by_length = {}
            for episode, record in enumerate(block):
                for question in record["questions"]:
                    answer = tokenizer(" " + question["answer"], add_special_tokens=False)["input_ids"]
                    limit = min(args.max_new_tokens, 2 * len(answer) + 8)
                    by_length.setdefault(len(prompt_ids(tokenizer, question["text"])), []).append(
                        (episode, question, limit)
                    )
            for group in by_length.values():
                group.sort(key=lambda asked: asked[2])  # a call runs as long as its longest limit
                for at in range(0, len(group), per_call):
                    part = group[at : at + per_call]
                    states = torch.cat([written[episode][0] for episode, _, _ in part])
                    slots = (
                        None if written[0][1] is None else torch.cat([written[episode][1] for episode, _, _ in part])
                    )
                    bank = None
                    if written[0][2] is not None:
                        rows = [(torch.tensor([row]), *written[episode][2]) for row, (episode, _, _) in enumerate(part)]
                        bank = join_banks(rows, len(part))
                    limits = [limit for _, _, limit in part]
                    questions = [question["text"] for _, question, _ in part]
                    kept = sample_group(model, layer, tokenizer, questions, states, slots, device, args.samples,
                                        limits, tally, bank)  # fmt: skip
                    for (_, question, _), replies in zip(part, kept, strict=True):
                        for reply in replies:
                            reply["reward"] = reward(reply["reply"], question["answer"])
                            rewards.append(reply["reward"])
                        question["samples"] = replies
                        tally["questions"] += 1
                        tally["samples"] += len(replies)
                        tally["varied"] += len({reply["reward"] for reply in replies}) > 1
            for record in block:
                out.write(json.dumps(record) + "\n")
            out.flush()
            logger.info(f"{first + len(block)} of {len(records)} episodes, {dict(tally)}")
    mean = sum(rewards) / max(len(rewards), 1)
    logger.info(f"done: {dict(tally)}, mean reward {mean:.4f}")


if __name__ == "__main__":
    main()
