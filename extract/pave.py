"""Product attribute extraction on WDC-PAVE: prompts a chat model, scores it with the benchmark's micro F1.

  python3 extract/pave.py run --test <test.jsonl> --train <train.jsonl> --base-url <OpenAI-compatible /v1> \
      --model <id> --shots 0 --out <preds.jsonl>
  python3 extract/pave.py score <preds.jsonl> [...]

Scoring follows Brinkmann et al. 2024 (pieutils/evaluation.py): per attribute, a stated value counts as correct when it
matches one of the annotated spans exactly; "n/a" or a missing key is no value.
"""

# ruff: noqa: T201  (a CLI: printed results are its interface)

import argparse
import concurrent.futures
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request

SYSTEM = "You extract product attribute values from product offers and answer with JSON only."


def load(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


# The attributes WDC-PAVE annotates per category, in the order an auto-mode answer lists them.
SCHEMA = {
    "Computers And Accessories": [
        "Product Type",
        "Manufacturer",
        "Processor Type",
        "Generation",
        "Part Number",
        "Interface",
        "Capacity",
        "Cache",
        "Processor Core",
        "Processor Quantity",
        "Clock Speed",
        "Bus Speed",
        "Thermal Design Power",
        "Rotational Speed",
        "Ports",
    ],
    "Home And Garden": [
        "Product Type",
        "Manufacturer",
        "Manufacturer Stock Number",
        "Retail UPC",
        "Material",
        "Stainless Steel Series",
        "Gauge",
        "Color",
        "Shape",
        "Width",
        "Depth",
        "Height",
        "Length",
        "Capacity",
        "Shelves",
        "Base",
        "Splash",
        "Voltage",
        "Heat",
        "Cooling",
    ],
    "Office Products": [
        "Product Type",
        "Brand",
        "Manufacturer Stock Number",
        "Retail UPC",
        "Color(s)",
        "Material",
        "Pack Quantity",
        "Width",
        "Height",
        "Depth",
        "Length",
        "Capacity",
        "Page Yield",
        "Paper Weight",
        "Sheet Perforation",
        "Binding",
        "Closure",
        "Mounting",
    ],
    "Jewelry": [
        "Product Type",
        "Brand",
        "Model Number",
        "Gender",
        "Metal Type",
        "Stones Type",
        "Stone Shape",
        "Stones Setting",
        "Stones Total Weight",
    ],
    "Grocery And Gourmet Food": [
        "Product Type",
        "Brand",
        "Flavor",
        "Size/Weight",
        "Pack Quantity",
        "Packing Type",
        "Manufacturer Stock Number",
        "Retail UPC",
    ],
}
MODES = ("fields", "auto")


def offer_text(row, with_category=True):
    text = f"Title: {row['input_title']}\nDescription: {row['input_description']}"
    return f"Category: {row['category']}\n{text}" if with_category else text


def ask(row, mode="fields"):
    """The user turn: "fields" names the attributes wanted, "auto" gives only the offer."""
    if mode == "auto":
        return (
            f"{offer_text(row, with_category=False)}\n\n"
            'Extract the product attributes as one JSON object: first "Category", then every attribute the offer '
            "states, each value copied exactly as it is written, as the shortest span that states it."
        )
    names = list(row["target_scores"])
    return (
        f"{offer_text(row)}\n\n"
        f"Extract these attributes: {', '.join(names)}.\n"
        "Return one JSON object with exactly these keys. Copy each value exactly as it is written in the title or "
        'description, as the shortest span that states it. Use "n/a" when the offer does not state the attribute.'
    )


def gold_values(row):
    return {a: next(iter(v)) for a, v in row["target_scores"].items()}


def answer(row, values, mode="fields"):
    """The assistant turn for these values: every asked key in prompt order, or Category and the stated ones."""
    if mode == "auto":
        stated = {a: values[a] for a in SCHEMA[row["category"]] if values.get(a, "n/a") != "n/a"}
        return json.dumps({"Category": row["category"], **stated}, ensure_ascii=False)
    return json.dumps({a: values[a] for a in row["target_scores"]}, ensure_ascii=False)


def words(row):
    return set(re.findall(r"[a-z0-9]+", f"{row['input_title']} {row['input_description']}".lower()))


def messages(row, train, shots, similar=False, mode="fields"):
    out = [{"role": "system", "content": SYSTEM}]
    same = [t for t in train if t["category"] == row["category"] and t["id"] != row["id"]]
    if similar:
        w = words(row)
        same.sort(key=lambda t: -len(w & words(t)) / (1 + len(w | words(t))))
        same = same[:shots][::-1]  # the closest example sits right before the question
    else:
        same = same[:shots]
    for t in same:
        out += [
            {"role": "user", "content": ask(t, mode)},
            {"role": "assistant", "content": answer(t, gold_values(t), mode)},
        ]
    return out + [{"role": "user", "content": ask(row, mode)}]


def _suffix_automaton(text):
    """Transitions of the suffix automaton of text: state 0 reads every substring, each state accepts."""
    nxt, link, length, last = [{}], [-1], [0], 0
    for c in text:
        cur = len(nxt)
        nxt.append({}), link.append(0), length.append(length[last] + 1)
        p = last
        while p != -1 and c not in nxt[p]:
            nxt[p][c] = cur
            p = link[p]
        if p != -1:
            q = nxt[p][c]
            if length[p] + 1 == length[q]:
                link[cur] = q
            else:
                clone = len(nxt)
                nxt.append(dict(nxt[q])), link.append(link[q]), length.append(length[p] + 1)
                while p != -1 and nxt[p].get(c) == q:
                    nxt[p][c] = clone
                    p = link[p]
                link[q] = link[cur] = clone
        last = cur
    return nxt


def _literal(text):
    """An EBNF string literal matching text exactly."""
    return json.dumps(text, ensure_ascii=False)


def grammar(row, mode="fields"):
    """xgrammar EBNF for the answer: the trained JSON layout, each value "n/a" or a substring of the title or the
    description, copied character for character."""
    sep = "\x00"
    nxt = _suffix_automaton(f"{row['input_title']}{sep}{row['input_description']}")
    rules = []
    for state, moves in enumerate(nxt):
        # A value's characters as they are written inside a JSON string.
        alts = " | ".join(
            f"{_literal(json.dumps(c, ensure_ascii=False)[1:-1])} s{t}" for c, t in sorted(moves.items()) if c != sep
        )
        if state == 0:
            rules.append(f"s0 ::= {alts}")
        else:
            rules.append(f"s{state} ::= ({alts})?" if alts else f's{state} ::= ""')
    span = '"\\"" s0 "\\""'
    if mode == "auto":
        bodies = []
        for i, (cat, names) in enumerate(SCHEMA.items()):
            pairs = " ".join(f'(", " {_literal(json.dumps(n) + ": ")} span)?' for n in names)
            rules.append(f"c{i} ::= {_literal(json.dumps(cat))} {pairs}")
            bodies.append(f"c{i}")
        root = f'root ::= "{{" {_literal(json.dumps("Category") + ": ")} ({" | ".join(bodies)}) "}}"'
    else:
        pairs = ' ", " '.join(f"{_literal(json.dumps(n) + ': ')} value" for n in row["target_scores"])
        root = f'root ::= "{{" {pairs} "}}"'
        rules.append('value ::= "\\"n/a\\"" | span')
    return "\n".join([root, f"span ::= {span}", *rules])


def chat(base_url, model, msgs, extra, token, max_tokens, retries=6):
    body = {"model": model, "messages": msgs, "temperature": 0, "max_tokens": max_tokens, **extra}
    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", **({"Authorization": f"Bearer {token}"} if token else {})},
    )
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                d = json.load(r)
            return d["choices"][0]["message"].get("content") or "", d.get("usage", {})
        except (urllib.error.URLError, TimeoutError, KeyError) as e:
            if attempt == retries - 1:
                return f"ERROR {e}", {}
            time.sleep(2**attempt)


def parse(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return d if isinstance(d, dict) else None


def run(args):
    test, train = load(args.test), load(args.train) if args.train else []
    extra = json.loads(args.extra) if args.extra else {}
    token = os.environ.get(args.token_env, "") if args.token_env else ""
    done = {}
    if os.path.exists(args.out):
        done = {r["id"]: r for r in load(args.out) if not r["raw"].startswith("ERROR")}
    todo = [r for r in test if r["id"] not in done]
    t0 = time.time()
    with open(args.out, "a") as f, concurrent.futures.ThreadPoolExecutor(args.workers) as pool:

        def body(r):
            return {**extra, "structured_outputs": {"grammar": grammar(r, args.mode)}} if args.constrain else extra

        futs = {
            pool.submit(
                chat,
                args.base_url,
                args.model,
                messages(r, train, args.shots, args.similar, args.mode),
                body(r),
                token,
                args.max_tokens,
            ): r
            for r in todo
        }
        for fut in concurrent.futures.as_completed(futs):
            r = futs[fut]
            raw, usage = fut.result()
            rec = {
                "id": r["id"],
                "category": r["category"],
                "target_scores": r["target_scores"],
                "raw": raw,
                "usage": usage,
                "model": args.model,
                "shots": args.shots,
                "mode": args.mode,
                "constrain": args.constrain,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
    print(f"{args.model}: {len(todo)} offers in {time.time() - t0:.0f} s", file=sys.stderr)


def counts(rows):
    c = {"nn": 0, "nv": 0, "vn": 0, "vc": 0, "vw": 0, "bad": 0}
    for r in rows:
        pred = parse(r["raw"])
        c["bad"] += pred is None
        pred = pred or {}
        for attr, values in r["target_scores"].items():
            targets = [v.strip() for v in values if v != "n/a"]
            p = pred.get(attr)
            p = None if p in (None, "n/a", "None", "", []) else p
            if isinstance(p, list):
                p = p[0]
            p = p.strip() if isinstance(p, str) else (None if p is None else str(p))
            if not targets:
                c["nn" if p is None else "nv"] += 1
            elif p is None:
                c["vn"] += 1
            else:
                c["vc" if p in targets else "vw"] += 1
    return c


def f1(c):
    p = c["vc"] / max(1, c["nv"] + c["vc"] + c["vw"])
    r = c["vc"] / max(1, c["vn"] + c["vc"] + c["vw"])
    return p, r, 2 * p * r / max(1e-9, p + r)


def score(paths):
    for path in paths:
        rows = load(path)
        c = counts(rows)
        p, r, f = f1(c)
        out_tok = sum(x.get("usage", {}).get("completion_tokens", 0) for x in rows)
        print(
            f"{os.path.basename(path):40s} n={len(rows)} F1 {100 * f:5.1f}  P {100 * p:5.1f}  R {100 * r:5.1f}  "
            f"invented {c['nv']}  missed {c['vn']}  wrong {c['vw']}  unparsed {c['bad']}  out_tok {out_tok}"
        )


def label_values(row, rec):
    """The labeler's values for every asked attribute of row, or None when its answer is unparsed or misses one. A value
    the offer's text does not contain becomes "n/a", since every benchmark value is a span of the offer."""
    names = list(row["target_scores"])
    pred = parse(rec["raw"])
    if pred is None or not set(names) <= set(pred):
        return None
    text = f"{row['input_title']} {row['input_description']}"
    values = {}
    for n in names:
        v = pred[n]
        v = v[0] if isinstance(v, list) and v else v
        v = "n/a" if v in (None, "", "None", []) else str(v).strip()
        values[n] = v if v == "n/a" or v in text else "n/a"
    return values


def labeled(offers_paths, label_paths):
    """Offers with the labels as their target_scores; a later label file overrides an earlier one per offer."""
    offers = {r["id"]: r for path in offers_paths for r in load(path)}
    out, dropped = {}, 0
    for path in label_paths:
        for rec in load(path):
            row = offers[rec["id"]]
            values = label_values(row, rec)
            if values is None:
                dropped += 1
                continue
            out[row["id"]] = {**row, "target_scores": {n: {v: 1} for n, v in values.items()}}
    return list(out.values()), dropped


def to_chat(args):
    """Writes SFT rows, one per offer and mode: the zero-shot prompt and, as the answer, the gold first span or the
    labels (pave.py labeled)."""
    rows, dropped = labeled(args.offers, args.inputs) if args.offers else ([], 0)
    if not args.offers:
        rows = [r for path in args.inputs for r in load(path)]
    kept = [
        {
            "id": row["id"],
            "mode": mode,
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": ask(row, mode)},
                {"role": "assistant", "content": answer(row, gold_values(row), mode)},
            ],
        }
        for row in rows
        for mode in args.modes
    ]
    with open(args.out, "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in kept)
    print(f"{len(kept)} rows, {dropped} unparsed or incomplete labels dropped")


def write_labeled(args):
    rows, dropped = labeled(args.offers, args.labels)
    with open(args.out, "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    print(f"{len(rows)} labeled offers, {dropped} unparsed or incomplete labels dropped")


def vote(args):
    """Labels from two labelers that agree, the tiebreaker's where they differ: writes the resolved offers as run
    records (--out) and, without a tiebreaker for them, the offers left to settle (--hard-out)."""
    offers = {r["id"]: r for path in args.offers for r in load(path)}
    second = {r["id"]: r for r in load(args.second)}
    tiebreak = {r["id"]: r for r in load(args.tiebreak)} if args.tiebreak else {}
    resolved, hard, agree, settled = [], [], 0, 0
    for rec in load(args.first):
        row = offers[rec["id"]]
        a = label_values(row, rec)
        b = label_values(row, second[rec["id"]]) if rec["id"] in second else None
        if a is None or b is None:
            continue
        if a == b:
            agree += 1
            values = a
        elif rec["id"] in tiebreak and (t := label_values(row, tiebreak[rec["id"]])) is not None:
            settled += 1
            values = {n: a[n] if a[n] == b[n] else t[n] for n in a}
        else:
            hard.append(row)
            continue
        resolved.append({"id": row["id"], "category": row["category"], "raw": json.dumps(values, ensure_ascii=False)})
    with open(args.out, "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in resolved)
    if args.hard_out:
        with open(args.hard_out, "w") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in hard)
    print(f"{agree} offers agree, {settled} settled by the tiebreaker, {len(hard)} left to settle")


def compare(path_a, path_b, rounds=2000, seed=0):
    """Paired bootstrap over offers of the micro-F1 difference b - a: the point value and its 95% interval."""
    a = {r["id"]: counts([r]) for r in load(path_a)}
    b = {r["id"]: counts([r]) for r in load(path_b)}
    ids = sorted(set(a) & set(b), key=str)

    def f1_of(table, sample):
        total = {"nn": 0, "nv": 0, "vn": 0, "vc": 0, "vw": 0, "bad": 0}
        for i in sample:
            for k, v in table[i].items():
                total[k] += v
        return f1(total)[2]

    rng = random.Random(seed)
    point = f1_of(b, ids) - f1_of(a, ids)
    diffs = []
    for _ in range(rounds):
        sample = [rng.choice(ids) for _ in ids]
        diffs.append(f1_of(b, sample) - f1_of(a, sample))
    diffs.sort()
    lo, hi = diffs[int(0.025 * rounds)], diffs[int(0.975 * rounds)]
    print(
        f"{os.path.basename(path_b)} - {os.path.basename(path_a)}: {100 * point:+.1f} F1 "
        f"[{100 * lo:+.1f}, {100 * hi:+.1f}] over {len(ids)} offers"
    )


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("run")
    a.add_argument("--test", required=True)
    a.add_argument("--train", default="", help="PAVE rows the shots come from; needed when --shots > 0")
    a.add_argument("--base-url", required=True)
    a.add_argument("--model", required=True)
    a.add_argument("--shots", type=int, default=0)
    a.add_argument("--out", required=True)
    a.add_argument("--workers", type=int, default=16)
    a.add_argument("--max-tokens", type=int, default=1024)
    a.add_argument("--mode", choices=MODES, default="fields")
    a.add_argument("--constrain", action="store_true", help="decode under grammar(): values copied from the offer")
    a.add_argument("--similar", action="store_true", help="pick the shots closest in wording, not the first ones")
    a.add_argument("--extra", default="", help="JSON merged into the request body")
    a.add_argument("--token-env", default="", help="environment variable holding the bearer token")
    s = sub.add_parser("score")
    s.add_argument("paths", nargs="+")
    d = sub.add_parser("compare", help="paired bootstrap of the F1 difference between two runs on the same offers")
    d.add_argument("a")
    d.add_argument("b")
    c = sub.add_parser("chat", help="write SFT rows from gold rows or labeled predictions")
    c.add_argument("inputs", nargs="+", help="PAVE rows (gold), or pave.py run outputs (labels) with --offers")
    c.add_argument("--offers", nargs="+", help="the offers the labels refer to")
    c.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    c.add_argument("--out", required=True)
    lb = sub.add_parser("labeled", help="write the offers with the labels as their gold")
    lb.add_argument("labels", nargs="+", help="pave.py run outputs; a later file overrides an earlier one")
    lb.add_argument("--offers", nargs="+", required=True)
    lb.add_argument("--out", required=True)
    v = sub.add_parser("vote", help="merge two labelers, a tiebreaker settling where they differ")
    v.add_argument("first")
    v.add_argument("second")
    v.add_argument("--tiebreak")
    v.add_argument("--offers", nargs="+", required=True)
    v.add_argument("--out", required=True)
    v.add_argument("--hard-out", help="write the offers the labelers differ on and no tiebreaker settles")
    args = ap.parse_args()
    {
        "run": run,
        "vote": vote,
        "score": lambda a: score(a.paths),
        "chat": to_chat,
        "compare": lambda a: compare(a.a, a.b),
        "labeled": write_labeled,
    }[args.cmd](args)


if __name__ == "__main__":
    main()
