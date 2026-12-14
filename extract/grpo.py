"""Offline GRPO rounds for the extractor: rollouts of the policy on labeled offers, rewarded by their per-offer F1.

  python3 extract/grpo.py sample --offers <labeled offers> --base-url <vLLM /v1> --model m --n 8 --out <rollouts>
  python3 extract/grpo.py groups --offers <labeled offers> --rollouts <rollouts> --out <offline GRPO rows>

Labeled offers are PAVE rows whose target_scores hold the labels (pave.py labeled). A rollout's reward is the
benchmark's F1 over that one offer's attributes, 1 for an offer with nothing to state and nothing stated, 0 unparsed.
"""

# ruff: noqa: T201  (a CLI: printed results are its interface)

import argparse
import concurrent.futures
import json
import random
import statistics
import sys
import time
import urllib.error
import urllib.request

from pave import MODES, counts, f1, load, messages


def sample_chat(base_url, msgs, n, temperature, max_tokens, seed, retries=6):
    body = {
        "model": "m",
        "messages": msgs,
        "n": n,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "seed": seed,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"{base_url}/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                return [c["message"].get("content") or "" for c in json.load(r)["choices"]]
        except (urllib.error.URLError, TimeoutError, KeyError):
            if attempt == retries - 1:
                raise
            time.sleep(2**attempt)


def sample(args):
    rows = load(args.offers)
    jobs = [(r, mode) for r in rows for mode in args.modes]
    t0 = time.time()
    with open(args.out, "w") as f, concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        futs = {
            pool.submit(
                sample_chat,
                args.base_url,
                messages(r, [], 0, mode=mode),
                args.n,
                args.temperature,
                args.max_tokens,
                args.seed + i,
            ): (r, mode)
            for i, (r, mode) in enumerate(jobs)
        }
        for fut in concurrent.futures.as_completed(futs):
            r, mode = futs[fut]
            f.write(json.dumps({"id": r["id"], "mode": mode, "completions": fut.result()}, ensure_ascii=False) + "\n")
    print(f"{len(jobs)} prompts x {args.n} in {time.time() - t0:.0f} s", file=sys.stderr)


def reward(row, completion):
    c = counts([{"raw": completion, "target_scores": row["target_scores"]}])
    if c["bad"]:
        return 0.0
    if c["vc"] + c["nv"] + c["vn"] + c["vw"] == 0:
        return 1.0
    return f1(c)[2]


def groups(args):
    """Writes one offline GRPO row per prompt whose rollouts differ in reward; tied groups teach nothing."""
    rows = {r["id"]: r for r in load(args.offers)}
    out, tied, means = [], 0, []
    for rec in load(args.rollouts):
        row = rows[rec["id"]]
        rewards = [reward(row, c) for c in rec["completions"]]
        means.append(statistics.mean(rewards))
        if max(rewards) == min(rewards):
            tied += 1
            continue
        out.append(
            {
                "prompt": messages(row, [], 0, mode=rec["mode"]),
                "completions": [[{"role": "assistant", "content": c}] for c in rec["completions"]],
                "rewards": rewards,
            }
        )
    random.Random(0).shuffle(out)
    with open(args.out, "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in out)
    print(f"mean reward {statistics.mean(means):.4f}; {len(out)} groups kept, {tied} tied")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--offers", required=True)
    s.add_argument("--base-url", required=True)
    s.add_argument("--n", type=int, default=8)
    s.add_argument("--temperature", type=float, default=1.0)
    s.add_argument("--max-tokens", type=int, default=1024)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--workers", type=int, default=256)
    s.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    s.add_argument("--out", required=True)
    g = sub.add_parser("groups")
    g.add_argument("--offers", required=True)
    g.add_argument("--rollouts", required=True)
    g.add_argument("--out", required=True)
    args = ap.parse_args()
    {"sample": sample, "groups": groups}[args.cmd](args)


if __name__ == "__main__":
    main()
