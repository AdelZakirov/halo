"""The self-distillation data: DAPO-Math-17k cleared of every evaluated problem (exact text, a shared 13-word run, or
an embedding near-duplicate), its prompts rendered as token ids for the vLLM sampler (looped/vllm_sample.py), and the
SFT rows picked from what gpt-oss-20b wrote: per problem, the shortest well-formed response whose answer is correct;
and the offline GRPO groups of a loop's own rollouts, graded right or wrong.

  python -m looped.data decontaminate --embedder <bge dir> --out <pool.jsonl> --report <report.json>
  python -m looped.data prompts --source <pool.jsonl | eval set> [--limit N] [--reasoning-effort high] --tokenizer <dir> \
      --out <prompts.jsonl>
  python -m looped.data select --prompts <prompts.jsonl> --responses <responses.jsonl> --out <sft.jsonl>
  python -m looped.data grade --prompts <prompts.jsonl> --responses <responses.jsonl> --variant <name> --out <records>
  python -m looped.data teachable --prompts <prompts.jsonl> --base <stock rollouts> --tokenizer <dir> --out <rows>
  python -m looped.data groups --prompts <prompts.jsonl> --responses <rollouts.jsonl> --tokenizer <dir> --out <groups> \
      [--reasoning-effort high] [--length-weight 0.5] [--cut-reward 0.5]
  python -m looped.data cuts --prompts <prompts.jsonl> --responses <rollouts.jsonl> --tokenizer <dir> --out <sft.jsonl>
  python -m looped.data direct --prompts <prompts.jsonl> --out <sft.jsonl>
"""

import argparse
import json
import logging
import random
import re
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from halo.log import configure_cli_logging
from looped import tasks
from looped.response_format import ResponseFormat, render_prompt, user_text

logger = logging.getLogger(__name__)

NGRAM = 13
NEAR_DUPLICATE = 0.9
_WORD = re.compile(r"[a-z0-9]+")


def _words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def _ngrams(words: list[str]) -> set[tuple[str, ...]]:
    return {tuple(words[index : index + NGRAM]) for index in range(len(words) - NGRAM + 1)}


@torch.no_grad()
def _embed(model, tokenizer, texts: list[str], batch_size: int = 128) -> torch.Tensor:
    vectors = []
    for start in range(0, len(texts), batch_size):
        batch = tokenizer(
            texts[start : start + batch_size], padding=True, truncation=True, max_length=512, return_tensors="pt"
        ).to(model.device)
        vectors.append(F.normalize(model(**batch).last_hidden_state[:, 0].float(), dim=-1).cpu())
    return torch.cat(vectors)


def decontaminate(embedder: str, out: Path, report: Path) -> None:
    """Writes the DAPO problems that match no evaluated problem, and a report of every removal with its reason."""
    evaluated = [problem for name in tasks.EVAL_SETS for problem in tasks.load_set(name)]
    pool = tasks.dapo_math()
    exact = {" ".join(_words(problem.question)): problem for problem in evaluated}
    grams = {}
    for problem in evaluated:
        for gram in _ngrams(_words(problem.question)):
            grams.setdefault(gram, problem)
    tokenizer = AutoTokenizer.from_pretrained(embedder)
    model = AutoModel.from_pretrained(embedder).eval().to("cuda" if torch.cuda.is_available() else "cpu")
    similarity = (
        _embed(model, tokenizer, [p.question for p in pool])
        @ _embed(model, tokenizer, [p.question for p in evaluated]).T
    )
    best, nearest = similarity.max(dim=1)
    removed, kept = [], []
    for index, problem in enumerate(pool):
        words = _words(problem.question)
        match, reason = exact.get(" ".join(words)), "exact"
        if match is None:
            match, reason = next((grams[g] for g in _ngrams(words) if g in grams), None), f"{NGRAM}-gram"
        if match is None and best[index] >= NEAR_DUPLICATE:
            match, reason = evaluated[nearest[index]], f"embedding {best[index]:.3f}"
        if match is None:
            kept.append(problem)
            continue
        removed.append(
            {
                "dapo_id": problem.id,
                "reason": reason,
                "set": match.set,
                "eval_id": match.id,
                "dapo": problem.question,
                "eval": match.question,
            }
        )
    kept_ids = {problem.id for problem in kept}
    closest = [i for i in sorted(range(len(pool)), key=lambda index: -best[index]) if pool[i].id in kept_ids]
    report.write_text(
        json.dumps(
            {
                "pool": len(pool),
                "kept": len(kept),
                "evaluated": Counter(p.set for p in evaluated),
                "checks": {
                    "exact": "lowercased alphanumeric words equal",
                    "ngram": f"any shared {NGRAM}-word run",
                    "embedding": f"{Path(embedder).name} CLS cosine >= {NEAR_DUPLICATE}",
                },
                "removed_by": Counter(r["reason"].split()[0] for r in removed),
                "removed": removed,
                "closest_kept": [
                    {
                        "dapo_id": pool[i].id,
                        "cosine": round(best[i].item(), 4),
                        "set": evaluated[nearest[i]].set,
                        "eval_id": evaluated[nearest[i]].id,
                        "dapo": pool[i].question,
                        "eval": evaluated[nearest[i]].question,
                    }
                    for i in closest[:40]
                ],
            },
            indent=1,
            ensure_ascii=False,
        )
    )
    with out.open("w") as file:
        for problem in kept:
            file.write(
                json.dumps(
                    {"set": problem.set, "id": problem.id, "question": problem.question, "answer": problem.answer}
                )
                + "\n"
            )
    logger.info(
        f"kept {len(kept)} of {len(pool)} DAPO problems; removed {Counter(r['reason'].split()[0] for r in removed)}"
    )


def _read(path: Path) -> list[dict]:
    with path.open() as file:
        return [json.loads(line) for line in file]


def prompts(source: str, limit: int | None, seed: int, tokenizer_path: str, out: Path, effort: str = "low") -> None:
    """Renders `limit` problems drawn with `seed` from a pool file (all of an evaluation set by name, or all of the
    file in its order without `limit`) at reasoning `effort`."""
    if source in tasks.EVAL_SETS:
        rows = [
            {"set": p.set, "id": p.id, "question": p.question, "answer": p.answer, "text": p.text}
            for p in tasks.load_set(source)
        ]
    else:
        rows = _read(Path(source))
        if limit is not None:
            rows = random.Random(seed).sample(rows, limit)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    with out.open("w") as file:
        for row in rows:
            row["prompt_ids"] = render_prompt(tokenizer, row.get("text") or user_text(row["question"]), effort)
            file.write(json.dumps(row) + "\n")


def select(prompts_path: Path, responses: Path, tokenizer_path: str, max_reasoning: int, out: Path) -> None:
    """Per problem, keeps the shortest response that is well formed (one analysis message, then a final answer that
    returns), opens its answer within `max_reasoning` tokens, and grades correct."""
    problems = {row["id"]: row for row in _read(prompts_path)}
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    marks = ResponseFormat.of(tokenizer)
    best: dict[str, tuple[int, dict]] = {}
    counts = Counter()
    for response in _read(responses):
        row = problems[response["id"]]
        counts["responses"] += 1
        text = tokenizer.decode(response["token_ids"], skip_special_tokens=False)
        parsed = marks.response.fullmatch(text)
        start = marks.answer_start(response["token_ids"])
        if parsed is None or start is None:
            counts["malformed"] += 1
            continue
        reasoning = start - len(marks.final_opening)
        if reasoning > max_reasoning:
            counts["over budget"] += 1
            continue
        problem = tasks.Problem(row["set"], row["id"], row["question"], row["answer"], user_text(row["question"]))
        if not tasks.is_correct(problem, parsed["final"]):
            counts["wrong"] += 1
            continue
        counts["correct"] += 1
        length = len(response["token_ids"])
        if row["id"] not in best or length < best[row["id"]][0]:
            sft = {
                "id": row["id"],
                "reasoning_effort": "low",
                "reasoning_tokens": reasoning,
                "messages": [
                    {"role": "user", "content": problem.text},
                    {"role": "assistant", "thinking": parsed["thinking"], "content": parsed["final"]},
                ],
            }
            best[row["id"]] = (length, sft)
    with out.open("w") as file:
        for problem_id in sorted(best):
            file.write(json.dumps(best[problem_id][1], ensure_ascii=False) + "\n")
    lengths = sorted(length for length, _ in best.values())
    logger.info(
        f"{dict(counts)}; {len(best)} of {len(problems)} problems kept, response tokens median "
        f"{lengths[len(lengths) // 2] if lengths else 0}, max {lengths[-1] if lengths else 0}"
    )


def _solve_rates(problems: dict[str, dict], responses: list[dict], marks: ResponseFormat) -> dict[str, float]:
    graded: dict[str, list[bool]] = {}
    for response in responses:
        row = problems[response["id"]]
        problem = tasks.Problem(row["set"], row["id"], row["question"], row["answer"], user_text(row["question"]))
        parsed = marks.response.fullmatch(response["text"])
        graded.setdefault(row["id"], []).append(parsed is not None and tasks.is_correct(problem, parsed["final"]))
    return {problem_id: sum(marks) / len(marks) for problem_id, marks in graded.items()}


def _decoded(tokenizer, path: Path) -> list[dict]:
    rows = _read(path)
    for row in rows:
        row["text"] = tokenizer.decode(row["token_ids"], skip_special_tokens=False)
    return rows


def teachable(prompts_path: Path, base: Path, tokenizer_path: str, solve_rate: tuple[float, float], out: Path) -> None:
    """Writes, shuffled with seed 0, the prompt rows of the problems the stock model's rollouts (`base`) solve at a
    rate within `solve_rate`: where a group of a policy's own rollouts mixes right and wrong answers and can teach."""
    problems = {row["id"]: row for row in _read(prompts_path)}
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    rates = _solve_rates(problems, _decoded(tokenizer, base), ResponseFormat.of(tokenizer))
    kept = [problems[i] for i, rate in sorted(rates.items()) if solve_rate[0] <= rate <= solve_rate[1]]
    random.Random(0).shuffle(kept)
    with out.open("w") as file:
        for row in kept:
            file.write(json.dumps(row) + "\n")
    logger.info(f"{len(kept)} of {len(rates)} problems solved at a rate within {solve_rate}")


def _length_bonuses(lengths: list[int], correct: list[bool]) -> list[float]:
    """Kimi k1.5's length reward over one group: 0.5 for its shortest response down to -0.5 for its longest, kept for a
    correct answer and capped at 0 for a wrong one, so a short wrong answer never outscores a long right one."""
    shortest, longest = min(lengths), max(lengths)
    if shortest == longest:
        return [0.0] * len(lengths)
    bonuses = [0.5 - (length - shortest) / (longest - shortest) for length in lengths]
    return [bonus if right else min(bonus, 0.0) for bonus, right in zip(bonuses, correct, strict=True)]


def groups(
    prompts_path: Path,
    responses: Path,
    tokenizer_path: str,
    out: Path,
    effort: str,
    length_weight: float,
    cut_reward: float | None = None,
) -> None:
    """Writes one offline GRPO group per problem from a policy's rollouts at reasoning `effort`: every well-formed
    response (one analysis message, then a final answer that returns) as a completion, rewarded 1 when its answer grades
    correct and 0 when not, plus `length_weight` times its length bonus within the group (_length_bonuses) when set. A
    response that never returns a final answer is left out, so the cap teaches nothing about length, unless
    `cut_reward` is set: then a response the cap cut scores it, rendered as its analysis and as much of its final answer
    as it wrote. At 0 a guess never scores below a cut, so the policy learns to stop early and guess; between 0 and 1 a
    guess pays only when it is right more often than `cut_reward`. A group whose completions all score alike teaches
    nothing and is dropped."""
    problems = {row["id"]: row for row in _read(prompts_path)}
    grouped: dict[str, list[tuple[list[dict], bool, float, int]]] = {}
    counts = Counter()
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    marks = ResponseFormat.of(tokenizer)
    for response in _decoded(tokenizer, responses):
        row = problems[response["id"]]
        counts["responses"] += 1
        parsed = marks.response.fullmatch(response["text"])
        cut = marks.cut.fullmatch(response["text"]) if response.get("finish_reason") == "length" else None
        if parsed is None and (cut_reward is None or cut is None):
            counts["no final answer"] += 1
            continue
        if parsed is None:
            counts["cut by the cap"] += 1
            correct, reward = False, cut_reward
            completion = [marks.completion(cut["thinking"], cut["final"] or "")]
        else:
            problem = tasks.Problem(row["set"], row["id"], row["question"], row["answer"], user_text(row["question"]))
            correct = tasks.is_correct(problem, parsed["final"])
            reward = float(correct)
            counts["correct" if correct else "wrong"] += 1
            completion = [marks.completion(parsed["thinking"], parsed["final"])]
        grouped.setdefault(row["id"], []).append((completion, correct, reward, len(response["token_ids"])))
    kept = 0
    with out.open("w") as file:
        for problem_id in sorted(grouped):
            completions, correct, rewards, lengths = zip(*grouped[problem_id], strict=True)
            rewards = list(rewards)
            if length_weight:
                bonuses = _length_bonuses(list(lengths), list(correct))
                rewards = [reward + length_weight * bonus for reward, bonus in zip(rewards, bonuses, strict=True)]
            if len(set(rewards)) < 2:
                continue
            kept += 1
            row = problems[problem_id]
            group = {
                "id": problem_id,
                "reasoning_effort": effort,
                "prompt": [{"role": "user", "content": user_text(row["question"])}],
                "completions": list(completions),
                "rewards": rewards,
            }
            file.write(json.dumps(group, ensure_ascii=False) + "\n")
    logger.info(f"{dict(counts)}; {kept} groups of {len(grouped)} problems with a final answer kept")


def cuts(
    prompts_path: Path, responses: Path, tokenizer_path: str, budgets: list[int], per_problem: int, out: Path
) -> None:
    """Writes SFT rows that answer from cut reasoning, as looped.evaluate forces an answer at a budget: per problem, up
    to `per_problem` of the model's correct well-formed responses, each cut at one budget drawn from `budgets` that
    falls inside its reasoning, followed by that response's own final answer. Trained on the answer alone, a row asks
    the model to reach the answer the full reasoning reached from a prefix of it."""
    problems = {row["id"]: row for row in _read(prompts_path)}
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    marks = ResponseFormat.of(tokenizer)
    opening = "<|channel|>analysis<|message|>"
    draw = random.Random(0)
    rows: dict[str, list[dict]] = {}
    counts = Counter()
    for response in _decoded(tokenizer, responses):
        row = problems[response["id"]]
        counts["responses"] += 1
        parsed = marks.response.fullmatch(response["text"])
        start = marks.answer_start(response["token_ids"])
        if parsed is None or start is None:
            counts["malformed"] += 1
            continue
        problem = tasks.Problem(row["set"], row["id"], row["question"], row["answer"], user_text(row["question"]))
        if not tasks.is_correct(problem, parsed["final"]):
            counts["wrong"] += 1
            continue
        inside = [budget for budget in budgets if budget < start - len(marks.forced_answer)]
        if not inside or len(rows.get(row["id"], [])) >= per_problem:
            counts["too short" if not inside else "spare"] += 1
            continue
        budget = draw.choice(inside)
        cut = tokenizer.decode(response["token_ids"][:budget], skip_special_tokens=False)
        if not cut.startswith(opening):
            counts["malformed"] += 1
            continue
        counts[f"cut at {budget}"] += 1
        rows.setdefault(row["id"], []).append(
            {
                "id": row["id"],
                "budget": budget,
                "reasoning_effort": "low",
                "messages": [
                    {"role": "user", "content": problem.text},
                    {"role": "assistant", "thinking": cut[len(opening) :], "content": parsed["final"]},
                ],
            }
        )
    kept = [cut for problem_rows in rows.values() for cut in problem_rows]
    draw.shuffle(kept)
    with out.open("w") as file:
        for cut in kept:
            file.write(json.dumps(cut, ensure_ascii=False) + "\n")
    logger.info(f"{dict(sorted(counts.items()))}; {len(kept)} rows from {len(rows)} problems")


def direct(prompts_path: Path, out: Path) -> None:
    """Writes SFT rows that answer with no reasoning, as looped.evaluate's `--direct` asks: an empty analysis message,
    then the problem's reference answer boxed. Trained on the answer alone, a row asks the model to compute the answer
    within its forward."""
    rows = _read(prompts_path)
    with out.open("w") as file:
        for row in rows:
            answer = {"role": "assistant", "thinking": "", "content": f"\\boxed{{{row['answer']}}}"}
            messages = [{"role": "user", "content": user_text(row["question"])}, answer]
            file.write(json.dumps({"id": row["id"], "reasoning_effort": "low", "messages": messages}) + "\n")
    logger.info(f"{len(rows)} rows")


def grade(prompts_path: Path, responses: Path, tokenizer_path: str, variant: str, out: Path) -> None:
    """Writes vLLM responses as looped.evaluate records (no budget), to compare engines on the same problems."""
    problems = {row["id"]: row for row in _read(prompts_path)}
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    marks = ResponseFormat.of(tokenizer)
    with out.open("w") as file:
        for response in _read(responses):
            row, tokens = problems[response["id"]], response["token_ids"]
            start = marks.answer_start(tokens)
            answer = None
            if start is not None:
                answer = tokenizer.decode(
                    [t for t in tokens[start:] if t not in marks.stops], skip_special_tokens=False
                )
            problem = tasks.Problem(row["set"], row["id"], row["question"], row["answer"], row.get("text", ""))
            record = {
                "variant": variant,
                "set": row["set"],
                "id": row["id"],
                "sample": response["sample"],
                "budget": None,
                "reasoning": start,
                "tokens": len(tokens),
                "forced": False,
                "finished": bool(tokens) and tokens[-1] in marks.stops,
                "correct": tasks.is_correct(problem, answer),
            }
            file.write(json.dumps(record) + "\n")


def main() -> None:
    configure_cli_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    clean = commands.add_parser("decontaminate")
    clean.add_argument("--embedder", required=True)
    clean.add_argument("--out", type=Path, required=True)
    clean.add_argument("--report", type=Path, required=True)
    render = commands.add_parser("prompts")
    render.add_argument("--source", required=True, help="a pool file, or an evaluation set's name")
    render.add_argument("--limit", type=int)
    render.add_argument("--seed", type=int, default=0)
    render.add_argument("--tokenizer", required=True)
    render.add_argument("--reasoning-effort", default="low", choices=("low", "medium", "high"))
    render.add_argument("--out", type=Path, required=True)
    pick = commands.add_parser("select")
    pick.add_argument("--prompts", type=Path, required=True)
    pick.add_argument("--responses", type=Path, required=True)
    pick.add_argument("--tokenizer", required=True)
    pick.add_argument("--max-reasoning", type=int, default=3072)
    pick.add_argument("--out", type=Path, required=True)
    marks = commands.add_parser("grade")
    marks.add_argument("--prompts", type=Path, required=True)
    marks.add_argument("--responses", type=Path, required=True)
    marks.add_argument("--tokenizer", required=True)
    marks.add_argument("--variant", required=True)
    marks.add_argument("--out", type=Path, required=True)
    teach = commands.add_parser("teachable")
    teach.add_argument("--prompts", type=Path, required=True)
    teach.add_argument("--base", type=Path, required=True, help="the stock model's rollouts on the prompts")
    teach.add_argument("--solve-rate", type=float, nargs=2, default=(0.2, 0.8), metavar=("LOW", "HIGH"))
    teach.add_argument("--tokenizer", required=True)
    teach.add_argument("--out", type=Path, required=True)
    group = commands.add_parser("groups")
    group.add_argument("--prompts", type=Path, required=True)
    group.add_argument("--responses", type=Path, required=True)
    group.add_argument("--tokenizer", required=True)
    group.add_argument("--reasoning-effort", default="low", choices=("low", "medium", "high"))
    group.add_argument("--length-weight", type=float, default=0.0, help="weight of the in-group length bonus")
    group.add_argument(
        "--cut-reward", type=float, default=None, help="score a response the cap cut this much, not drop it"
    )
    group.add_argument("--out", type=Path, required=True)
    cut = commands.add_parser("cuts")
    cut.add_argument("--prompts", type=Path, required=True)
    cut.add_argument("--responses", type=Path, required=True)
    cut.add_argument("--tokenizer", required=True)
    cut.add_argument("--budgets", type=int, nargs="+", default=[256, 512, 1024, 2048])
    cut.add_argument("--per-problem", type=int, default=2)
    cut.add_argument("--out", type=Path, required=True)
    answer = commands.add_parser("direct")
    answer.add_argument("--prompts", type=Path, required=True)
    answer.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "direct":
        direct(args.prompts, args.out)
    elif args.command == "cuts":
        cuts(args.prompts, args.responses, args.tokenizer, args.budgets, args.per_problem, args.out)
    elif args.command == "teachable":
        teachable(args.prompts, args.base, args.tokenizer, tuple(args.solve_rate), args.out)
    elif args.command == "groups":
        groups(
            args.prompts,
            args.responses,
            args.tokenizer,
            args.out,
            args.reasoning_effort,
            args.length_weight,
            args.cut_reward,
        )
    elif args.command == "grade":
        grade(args.prompts, args.responses, args.tokenizer, args.variant, args.out)
    elif args.command == "decontaminate":
        decontaminate(args.embedder, args.out, args.report)
    elif args.command == "prompts":
        prompts(args.source, args.limit, args.seed, args.tokenizer, args.out, args.reasoning_effort)
    else:
        select(args.prompts, args.responses, args.tokenizer, args.max_reasoning, args.out)


if __name__ == "__main__":
    main()
