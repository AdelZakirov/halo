"""The problem sets the looped runs train and evaluate on, read offline from the HF cache, and their grading: a math
answer is the final channel's last boxed expression checked by math-verify against the reference, a multiple-choice
answer the letter Halo's QA grader reads from it."""

import random
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from huggingface_hub import snapshot_download
from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify

from halo.environments.tasks.qa import MULTIPLE_CHOICE_LETTERS, multiple_choice_match, render_choices
from halo.rewards.graders.matching import extract_last_boxed
from looped.response_format import user_text

CHOICE_INSTRUCTION = "Answer with the letter of the correct option within \\boxed{}."
_DAPO_HEAD = (
    "Solve the following math problem step by step. The last line of your response should be of the form "
    "Answer: $Answer (without quotes) where $Answer is the answer to the problem.\n\n"
)
_DAPO_TAIL = '\n\nRemember to put your answer on its own line after "Answer:".'
_MMLU_PRO_PER_CATEGORY = 50


@dataclass(frozen=True)
class Problem:
    """One question: `id` is unique within its set, `text` the user turn, `answer` the reference (a choice letter
    when `choices` is set)."""

    set: str
    id: str
    question: str
    answer: str
    text: str
    choices: bool = False


def _snapshot(repo_id: str) -> str:
    return snapshot_download(repo_id, repo_type="dataset", local_files_only=True)


def _parquet(repo_id: str, pattern: str, columns: list[str] | None = None) -> pd.DataFrame:
    files = sorted(Path(_snapshot(repo_id)).glob(pattern))
    if not files:
        raise FileNotFoundError(f"no {pattern} under the cached {repo_id}: fetch it into HF_HOME first")
    return pd.concat([pd.read_parquet(file, columns=columns) for file in files], ignore_index=True)


def _math(set_name: str, rows) -> list[Problem]:
    return [Problem(set_name, str(id_), question, str(answer), user_text(question)) for id_, question, answer in rows]


def math500() -> list[Problem]:
    frame = pd.read_json(f"{_snapshot('HuggingFaceH4/MATH-500')}/test.jsonl", lines=True)
    return _math("math500", zip(frame.unique_id, frame.problem, frame.answer, strict=True))


def matharena(name: str) -> list[Problem]:
    """A MathArena set with integer answers (aime_2026, hmmt_feb_2026, hmmt_nov_2025, smallmath)."""
    frame = _parquet(f"MathArena/{name}", "data/train-*.parquet")
    return _math(name, zip(frame.problem_idx, frame.problem, frame.answer, strict=True))


def mmlu_pro(per_category: int = _MMLU_PRO_PER_CATEGORY, seed: int = 0) -> list[Problem]:
    """`per_category` questions drawn with `seed` from each MMLU-Pro test category, in question-id order."""
    frame = _parquet("TIGER-Lab/MMLU-Pro", "data/test-*.parquet")
    picked = []
    for _, group in sorted(frame.groupby("category")):
        picked.extend(random.Random(seed).sample(sorted(group.index), min(per_category, len(group))))
    problems = []
    for row in frame.loc[sorted(picked)].itertuples():
        options = list(row.options)
        if MULTIPLE_CHOICE_LETTERS[row.answer_index] != row.answer:
            raise ValueError(f"MMLU-Pro {row.question_id}: answer {row.answer} is not option {row.answer_index}")
        question = f"{row.question}\n\n{render_choices(options)}"
        problems.append(
            Problem(
                "mmlu_pro", str(row.question_id), question, row.answer, user_text(question, CHOICE_INSTRUCTION), True
            )
        )
    return problems


def dapo_math() -> list[Problem]:
    """DAPO-Math-17k's distinct problems (its rows repeat each one), the instruction it wraps them in removed."""
    frame = _parquet(
        "BytedTsinghua-SIA/DAPO-Math-17k", "data/*.parquet", columns=["prompt", "reward_model", "extra_info"]
    )
    problems, seen = [], set()
    for prompt, reward, extra in zip(frame.prompt, frame.reward_model, frame.extra_info, strict=True):
        content = prompt[0]["content"]
        if content in seen:
            continue
        seen.add(content)
        if not (content.startswith(_DAPO_HEAD) and content.endswith(_DAPO_TAIL)):
            raise ValueError(f"DAPO-Math row {extra['index']} is not wrapped in the instruction this loader strips")
        question = content[len(_DAPO_HEAD) : -len(_DAPO_TAIL)].strip()
        problems.append(
            Problem("dapo", str(extra["index"]), question, str(reward["ground_truth"]), user_text(question))
        )
    return problems


EVAL_SETS = {
    "math500": math500,
    "aime_2026": lambda: matharena("aime_2026"),
    "hmmt_feb_2026": lambda: matharena("hmmt_feb_2026"),
    "hmmt_nov_2025": lambda: matharena("hmmt_nov_2025"),
    "smallmath": lambda: matharena("smallmath"),
    "mmlu_pro": mmlu_pro,
}


def load_set(name: str) -> list[Problem]:
    if name not in EVAL_SETS:
        raise ValueError(f"unknown problem set {name!r}; known: {sorted(EVAL_SETS)}")
    return EVAL_SETS[name]()


def is_correct(problem: Problem, answer_text: str | None) -> bool:
    """Grades a final answer: None (no answer opened) and an answer with no boxed expression score as wrong."""
    if not answer_text:
        return False
    boxed = extract_last_boxed(answer_text)
    if boxed is None:
        return False
    if problem.choices:
        return multiple_choice_match(f"\\boxed{{{boxed}}}", problem.answer)
    gold = parse(f"${problem.answer}$", extraction_config=[LatexExtractionConfig(), ExprExtractionConfig()])
    predicted = parse(f"$\\boxed{{{boxed}}}$", extraction_config=[LatexExtractionConfig(), ExprExtractionConfig()])
    return bool(gold) and bool(predicted) and verify(gold, predicted)
