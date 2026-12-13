"""Evaluates one gpt-oss-20b variant (stock, LoRA, or looped at a given number of passes) on problem sets at several
reasoning budgets, with k samples per problem whose keys depend only on (set, problem, sample), so every variant draws
the same noise. Each response runs once at the largest budget; a smaller budget reuses it when its answer opened in
time, and otherwise continues from the reasoning cut at that budget plus the forced answer opening, which writes what a
run made at that budget would. `--natural` instead runs without forcing, to compare with vLLM. `--answer-only` lets
the stock model reason and the variant write every answer: the stock records are written as variant `stock-reasoning`,
and the variant's as `--variant`, each answer continued from the same reasoning (cut at the budget, or whole when it
ended in time) under the same noise, so the pair differs only in who answered. `--direct N` answers with no reasoning:
an empty analysis message, then the boxed value written from the forward alone (budget 0).

  python -m looped.evaluate --model <dir> [--loop <dir> --passes T | --adapter <dir>] --sets math500,aime_2026 \
      --samples 4 --budgets 512,1024,2048,4096 --out <records.jsonl>
"""

import argparse
import json
import logging
import random
import time
import zlib
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, Mxfp4Config

from halo.log import configure_cli_logging
from halo.model_loading.dtype import configure_float32_matmul_precision
from halo.model_loading.finalization import finalize_loaded_model
from looped import tasks
from looped.attention import NAME as GROUPED_EAGER
from looped.generate import Job, sample
from looped.model import load_loop
from looped.response_format import BOXED_OPENING, DIRECT_ANSWER, ResponseFormat, render_prompt

logger = logging.getLogger(__name__)


def load_variant(model_dir: str, loop: str | None, passes: int | None, adapter: str | None):
    """gpt-oss-20b in bf16 (experts dequantized from MXFP4) with eager attention over grouped heads, which keeps the
    sinks, and grouped expert GEMMs; with a loop installed from `loop` (a directory or a Hub repo) at `passes`, or a
    LoRA adapter merged in. Runs Halo's post-load finalization, as training's loader does: it recomputes the
    non-persistent buffers (the rotary tables) that transformers materializes uninitialized."""
    configure_float32_matmul_precision()
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        dtype=torch.bfloat16,
        quantization_config=Mxfp4Config(dequantize=True),
        attn_implementation=GROUPED_EAGER,
        experts_implementation="grouped_mm",
        device_map="cuda",
    )
    finalize_loaded_model(model, model_dir if Path(model_dir).is_dir() else None)
    if loop is not None:
        load_loop(model, loop if Path(loop).is_dir() else snapshot_download(loop), passes=passes)
    if adapter is not None:
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    return model.eval()


def _key(problem: tasks.Problem, index: int) -> int:
    return zlib.crc32(f"{problem.set}/{problem.id}/{index}".encode())


def _answer(tokenizer, marks: ResponseFormat, tokens: list[int]) -> str:
    return tokenizer.decode([token for token in tokens if token not in marks.stops], skip_special_tokens=False)


def _answer_from_stock_reasoning(model, runs, budgets, marks, tokenizer, args) -> dict:
    """Writes the variant's answer after each stock response's reasoning at every budget: the reasoning cut at the
    budget plus the forced answer opening, or the whole reasoning with its own opening when it ended in time. Budgets
    that share a cut share one answer. Returns the records and the sampling counters."""
    tails, uses = {}, []
    for problem, index, prompt, job in runs:
        base = {"variant": args.variant, "set": problem.set, "id": problem.id, "sample": index}
        start = marks.answer_start(job.tokens)
        for budget in budgets:
            forced = job.forced or start is None or start > budget
            if forced:
                cut, reasoning = job.tokens[: min(budget, job.reasoning or budget)] + list(marks.forced_answer), budget
            else:
                cut, reasoning = job.tokens[:start], start
            if (index, problem.set, problem.id, len(cut)) not in tails:
                tails[(index, problem.set, problem.id, len(cut))] = Job(
                    prompt + cut, job.key, answer_cap=args.answer_cap, offset=len(cut), answer_open=True
                )
            uses.append((base, problem, budget, reasoning, forced, tails[(index, problem.set, problem.id, len(cut))]))
    counters = sample(
        model,
        list(tails.values()),
        marks,
        tokenizer.pad_token_id,
        batch_size=args.batch_size,
        batch_tokens=args.continuation_tokens,
    )
    records = [
        {
            **base,
            "budget": budget,
            "reasoning": reasoning,
            "tokens": tail.offset + len(tail.tokens),
            "forced": forced,
            "finished": tail.finished,
            "correct": tasks.is_correct(problem, _answer(tokenizer, marks, tail.tokens)),
        }
        for base, problem, budget, reasoning, forced, tail in uses
    ]
    return counters | {"records": records}


def _direct_answers(model, problems, marks, tokenizer, args) -> tuple[list[dict], dict]:
    """Writes each problem's boxed value right after an empty analysis message (DIRECT_ANSWER), so the answer comes
    from the forward alone; returns the records (budget 0) and the sampling counters."""
    opening = tokenizer.encode(DIRECT_ANSWER, add_special_tokens=False)
    runs = []
    for problem in problems:
        prefix = render_prompt(tokenizer, problem.text, args.reasoning_effort) + opening
        for index in range(args.seed * args.samples, (args.seed + 1) * args.samples):
            job = Job(prefix, _key(problem, index), answer_cap=args.direct, max_new=args.direct, answer_open=True)
            runs.append((problem, index, job))
    counters = sample(model, [job for *_, job in runs], marks, tokenizer.pad_token_id, batch_size=args.batch_size)
    records = [
        {
            "variant": args.variant,
            "set": problem.set,
            "id": problem.id,
            "sample": index,
            "budget": 0,
            "reasoning": 0,
            "tokens": len(job.tokens),
            "forced": True,
            "finished": job.finished,
            "correct": tasks.is_correct(problem, BOXED_OPENING + _answer(tokenizer, marks, job.tokens)),
        }
        for problem, index, job in runs
    ]
    return records, counters


def _write(records: list[dict], counters: dict, budgets: list[int], args, started: float) -> None:
    """Writes the records and their summary (accuracy per set and budget) beside them; counters holds the sampling
    counters plus the response and continuation counts."""
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as file:
        for record in records:
            file.write(json.dumps(record) + "\n")
    elapsed = time.monotonic() - started
    summary = {
        "variant": args.variant,
        "responses": counters["responses"],
        "continuations": counters["continuations"],
        "generated_tokens": counters["tokens"],
        "seconds": round(elapsed),
        "tokens_per_second": round(counters["tokens"] / elapsed),
        "args": vars(args) | {"out": str(args.out)},
    }
    for name in args.sets.split(","):
        for budget in [None] if args.natural else budgets:
            rows = [r for r in records if r["variant"] == args.variant and r["set"] == name and r["budget"] == budget]
            summary[f"{name}@{budget}"] = round(sum(r["correct"] for r in rows) / max(len(rows), 1), 4)
    args.out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=1))
    logger.info(json.dumps(summary))


def main() -> None:
    configure_cli_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--loop")
    parser.add_argument("--passes", type=int)
    parser.add_argument("--adapter")
    parser.add_argument("--variant", required=True, help="name written into every record")
    parser.add_argument("--sets", required=True)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0, help="samples seed*samples onward: other seeds, other noise")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--subset", type=int, help="this many problems of each set, drawn with seed 0")
    parser.add_argument("--reasoning-effort", default="low", choices=("low", "medium", "high"))
    parser.add_argument("--budgets", default="256,512,1024,2048,4096")
    parser.add_argument("--answer-cap", type=int, default=1024)
    parser.add_argument("--natural", type=int, help="no forcing: write up to this many tokens")
    parser.add_argument("--answer-only", action="store_true", help="stock reasoning, the variant's answers")
    parser.add_argument(
        "--direct",
        type=int,
        help="no reasoning: the boxed value right after an empty analysis, up to this many tokens",
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument(
        "--continuation-tokens", type=int, help="cache positions a batch of cut responses may hold (rows x length)"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    marks = ResponseFormat.of(tokenizer)
    if args.answer_only and args.natural:
        parser.error("--answer-only forces answers at every budget; it cannot run with --natural")
    if args.direct and (args.answer_only or args.natural):
        parser.error("--direct answers with no reasoning; it cannot run with --answer-only or --natural")
    if args.answer_only:
        model = load_variant(args.model, None, None, None)
    else:
        model = load_variant(args.model, args.loop, args.passes, args.adapter)
    problems = []
    for name in args.sets.split(","):
        loaded = tasks.load_set(name)[: args.limit]
        if args.subset is not None:
            loaded = [loaded[at] for at in sorted(random.Random(0).sample(range(len(loaded)), args.subset))]
        problems.extend(loaded)
    budgets = [0] if args.direct else sorted(int(budget) for budget in args.budgets.split(","))
    started = time.monotonic()
    if args.direct:
        records, counters = _direct_answers(model, problems, marks, tokenizer, args)
        _write(records, counters | {"responses": len(records), "continuations": 0}, budgets, args, started)
        return

    runs = []
    for problem in problems:
        prompt = render_prompt(tokenizer, problem.text, args.reasoning_effort)
        for index in range(args.seed * args.samples, (args.seed + 1) * args.samples):
            if args.natural:
                job = Job(prompt, _key(problem, index), budget=None, answer_cap=args.natural, max_new=args.natural)
            else:
                job = Job(
                    prompt,
                    _key(problem, index),
                    budget=budgets[-1],
                    answer_cap=args.answer_cap,
                    max_new=budgets[-1] + len(marks.forced_answer) + args.answer_cap,
                )
            runs.append((problem, index, prompt, job))
    counters = sample(model, [job for *_, job in runs], marks, tokenizer.pad_token_id, batch_size=args.batch_size)

    records, continued = [], []
    for problem, index, prompt, job in runs:
        start = marks.answer_start(job.tokens)
        answer = None if start is None else _answer(tokenizer, marks, job.tokens[start:])
        variant = "stock-reasoning" if args.answer_only else args.variant
        base = {"variant": variant, "set": problem.set, "id": problem.id, "sample": index}
        if args.natural:
            records.append(
                {
                    **base,
                    "budget": None,
                    "reasoning": job.reasoning,
                    "tokens": len(job.tokens),
                    "forced": False,
                    "finished": job.finished,
                    "correct": tasks.is_correct(problem, answer),
                }
            )
            continue
        for budget in budgets:
            in_time = (job.reasoning is not None and job.reasoning <= budget) or len(job.tokens) <= budget
            if budget == budgets[-1] or in_time:
                records.append(
                    {
                        **base,
                        "budget": budget,
                        "reasoning": job.reasoning,
                        "tokens": len(job.tokens),
                        "forced": job.forced,
                        "finished": job.finished,
                        "correct": tasks.is_correct(problem, answer),
                    }
                )
            else:
                cut = job.tokens[:budget] + list(marks.forced_answer)
                tail = Job(prompt + cut, job.key, answer_cap=args.answer_cap, offset=len(cut), answer_open=True)
                continued.append((base, problem, budget, tail))
    if continued:
        more = sample(
            model,
            [job for *_, job in continued],
            marks,
            tokenizer.pad_token_id,
            batch_size=args.batch_size,
            batch_tokens=args.continuation_tokens,
        )
        counters = {name: counters[name] + more[name] for name in ("tokens", "steps", "seconds")}
    for base, problem, budget, tail in continued:
        answer = _answer(tokenizer, marks, tail.tokens)
        records.append(
            {
                **base,
                "budget": budget,
                "reasoning": budget,
                "tokens": budget + len(tail.tokens),
                "forced": True,
                "finished": tail.finished,
                "correct": tasks.is_correct(problem, answer),
            }
        )
    if args.answer_only:
        if args.loop is not None:
            load_loop(
                model, args.loop if Path(args.loop).is_dir() else snapshot_download(args.loop), passes=args.passes
            )
        if args.adapter is not None:
            model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload().eval()
        answered = _answer_from_stock_reasoning(model, runs, budgets, marks, tokenizer, args)
        records.extend(answered.pop("records"))
        counters = {name: counters[name] + answered[name] for name in ("tokens", "steps", "seconds")}

    _write(records, counters | {"responses": len(runs), "continuations": len(continued)}, budgets, args, started)


if __name__ == "__main__":
    main()
