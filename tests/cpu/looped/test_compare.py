"""The variant comparison: a variant better on every problem gets a positive difference whose interval excludes zero
and a small p-value, an identical one a zero difference and p = 1, and the budget to reach the reference's top
accuracy is read off the curve in log2 of the budget. Each row also carries its mean response length and finished share."""

import pytest

from looped.compare import _budget_to_reach, compare


def _records(variant, correct_of, problems=40, samples=4, budgets=(512, 4096)):
    return [
        {
            "variant": variant,
            "set": "s",
            "id": str(problem),
            "sample": sample,
            "budget": budget,
            "correct": correct_of(problem, sample, budget),
            "reasoning": budget // 2,
            "tokens": budget // 2 + sample,
            "finished": sample % 2 == 0,
        }
        for problem in range(problems)
        for sample in range(samples)
        for budget in budgets
    ]


def _row(result, variant, budget):
    return next(r for r in result["sets"]["s"]["rows"] if r["variant"] == variant and r["budget"] == budget)


def test_a_variant_better_on_every_problem_is_significant():
    base = _records("stock", lambda p, s, b: s < 2)
    better = _records("loop", lambda p, s, b: s < 3)
    same = _records("copy", lambda p, s, b: s < 2)
    result = compare(base + better + same, "stock")
    row = _row(result, "loop", 4096)["vs_reference"]
    assert row["difference"] == pytest.approx(0.25)
    assert row["ci95"][0] > 0 and row["p"] < 0.001
    row = _row(result, "copy", 4096)["vs_reference"]
    assert row["difference"] == 0 and row["p"] == 1.0


def test_a_mixed_difference_is_not_significant():
    base = _records("stock", lambda p, s, b: s < 2)
    noisy = _records("loop", lambda p, s, b: (s < 3) if p % 2 else (s < 1))
    row = _row(compare(base + noisy, "stock"), "loop", 512)["vs_reference"]
    assert row["difference"] == 0 and row["ci95"][0] < 0 < row["ci95"][1] and row["p"] > 0.5


def test_a_row_carries_its_mean_length_and_finished_share():
    row = _row(compare(_records("stock", lambda p, s, b: True), "stock"), "stock", 512)
    assert row["mean_tokens"] == pytest.approx(256 + 1.5)
    assert row["finished"] == pytest.approx(0.5)


def test_the_budget_to_reach_interpolates_in_log2():
    curve = [(512, 0.4), (1024, 0.5), (2048, 0.7)]
    assert _budget_to_reach(0.4, curve) == 512
    assert _budget_to_reach(0.6, curve) == pytest.approx(2**10.5)
    assert _budget_to_reach(0.8, curve) is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
