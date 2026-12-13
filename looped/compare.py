"""Compares variants evaluated by looped.evaluate on the same problems and sample keys. Per set and budget: each
variant's accuracy (mean over problems of its mean over samples) with a 95% bootstrap interval over problems, and its
difference from the reference variant with a paired 95% bootstrap interval and a two-sided paired sign-flip p-value
over problems, its mean response length in tokens and its share of responses that finished. Per set: the budget at which a variant first reaches the reference's accuracy at the largest budget
(linear in log2 of the budget between measured budgets), and its mean reasoning length at the largest budget.

  python -m looped.compare <records.jsonl>... --reference stock --out <comparison.json>
"""

import argparse
import json
import logging
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

RESAMPLES = 10_000


def _per_problem(records: list[dict]) -> dict[tuple, dict[tuple, list]]:
    """{(variant, set, budget): {problem id: [(sample, correct, reasoning)]}}"""
    table: dict[tuple, dict] = defaultdict(lambda: defaultdict(list))
    for record in records:
        key = (record["variant"], record["set"], record["budget"])
        table[key][record["id"]].append((record["sample"], record["correct"], record["reasoning"]))
    return table


def _paired(a: dict, b: dict) -> tuple[np.ndarray, np.ndarray]:
    """Per-problem mean correctness of two variants over the samples both hold, in one problem order."""
    problems = sorted(set(a) & set(b))
    left, right = [], []
    for problem in problems:
        samples_a = {sample: correct for sample, correct, _ in a[problem]}
        samples_b = {sample: correct for sample, correct, _ in b[problem]}
        shared = sorted(set(samples_a) & set(samples_b))
        if not shared:
            continue
        left.append(np.mean([samples_a[s] for s in shared]))
        right.append(np.mean([samples_b[s] for s in shared]))
    return np.array(left), np.array(right)


def _interval(values: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    index = rng.integers(0, len(values), size=(RESAMPLES, len(values)))
    means = values[index].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def _sign_flip_p(differences: np.ndarray, rng: np.random.Generator) -> float:
    observed = abs(differences.mean())
    if observed == 0:
        return 1.0
    signs = rng.choice((-1.0, 1.0), size=(RESAMPLES, len(differences)))
    flipped = np.abs((signs * differences).mean(axis=1))
    return float((1 + (flipped >= observed - 1e-12).sum()) / (RESAMPLES + 1))


def _budget_to_reach(target: float, curve: list[tuple[int, float]]) -> float | None:
    """The smallest budget at which the curve reaches `target`, linear in log2(budget) between points."""
    previous = None
    for budget, accuracy in curve:
        if accuracy >= target:
            if previous is None or previous[1] >= target:
                return float(budget)
            (b0, a0), (b1, a1) = previous, (budget, accuracy)
            fraction = (target - a0) / (a1 - a0)
            return float(2 ** (math.log2(b0) + fraction * (math.log2(b1) - math.log2(b0))))
        previous = (budget, accuracy)
    return None


def compare(records: list[dict], reference: str, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    table = _per_problem(records)
    responses: dict[tuple, list[tuple[int, bool]]] = defaultdict(list)
    for record in records:
        responses[record["variant"], record["set"], record["budget"]].append((record["tokens"], record["finished"]))
    variants = sorted({key[0] for key in table}, key=lambda v: (v != reference, v))
    sets = sorted({key[1] for key in table})
    result = {"reference": reference, "resamples": RESAMPLES, "sets": {}}
    for name in sets:
        budgets = sorted({key[2] for key in table if key[1] == name}, key=lambda b: (b is None, b))
        rows = []
        for budget in budgets:
            base = table.get((reference, name, budget))
            for variant in variants:
                cells = table.get((variant, name, budget))
                if cells is None:
                    continue
                means = np.array([np.mean([c for _, c, _ in samples]) for samples in cells.values()])
                row = {
                    "variant": variant,
                    "budget": budget,
                    "problems": len(cells),
                    "samples": sum(len(s) for s in cells.values()),
                    "accuracy": float(means.mean()),
                    "ci95": _interval(means, rng),
                    "mean_tokens": float(np.mean([t for t, _ in responses[variant, name, budget]])),
                    "finished": float(np.mean([f for _, f in responses[variant, name, budget]])),
                }
                if base is not None and variant != reference:
                    left, right = _paired(cells, base)
                    differences = left - right
                    row["vs_reference"] = {
                        "difference": float(differences.mean()),
                        "ci95": _interval(differences, rng),
                        "p": _sign_flip_p(differences, rng),
                        "paired_problems": len(differences),
                    }
                rows.append(row)
        summary = {}
        forced = [b for b in budgets if b is not None]
        if forced:
            top = forced[-1]
            target = next((r["accuracy"] for r in rows if r["variant"] == reference and r["budget"] == top), None)
            for variant in variants:
                curve = [
                    (r["budget"], r["accuracy"]) for r in rows if r["variant"] == variant and r["budget"] in forced
                ]
                cells = table.get((variant, name, top), {})
                # A response with no final answer has no reasoning length.
                lengths = [r for samples in cells.values() for _, _, r in samples if r is not None]
                summary[variant] = {
                    "budget_to_reach_reference_at_top": None if target is None else _budget_to_reach(target, curve),
                    "mean_reasoning_at_top": float(np.mean(lengths)) if lengths else None,
                }
        result["sets"][name] = {"rows": rows, "summary": summary}
    return result


def _log(result: dict) -> None:
    for name, block in result["sets"].items():
        logger.info(name)
        for row in block["rows"]:
            line = (
                f"  {row['variant']:>16} @ {row['budget']!s:>5}: {row['accuracy']:.3f} "
                f"[{row['ci95'][0]:.3f}, {row['ci95'][1]:.3f}], {row['mean_tokens']:.0f} tokens, "
                f"{row['finished']:.0%} finished"
            )
            if "vs_reference" in row:
                diff = row["vs_reference"]
                line += (
                    f"  Δ {diff['difference']:+.3f} [{diff['ci95'][0]:+.3f}, {diff['ci95'][1]:+.3f}] p={diff['p']:.4f}"
                )
            logger.info(line)
        for variant, values in block["summary"].items():
            logger.info(f"  {variant}: {values}")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("records", nargs="+", type=Path)
    parser.add_argument("--reference", default="stock")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    records = []
    for path in args.records:
        with path.open() as file:
            records.extend(json.loads(line) for line in file)
    result = compare(records, args.reference)
    _log(result)
    if args.out is not None:
        args.out.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
