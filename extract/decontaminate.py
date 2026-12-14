"""Removes training offers that equal or nearly equal an eval offer, and writes a report of what it removed.

  python3 extract/decontaminate.py --eval <PAVE jsonl> [...] --train <jsonl> [...] --out-dir <dir> --report <json>

An offer is removed when it shares the eval offer's id or normalized title, or when the character 5-gram Jaccard
similarity of title + description reaches --text (default 0.7) or that of the title alone reaches --title (0.85).
Training files are PAVE rows (input_title, input_description) or chat rows (pave.py chat); each is written to
--out-dir under its own name with the removed rows left out.
"""

# ruff: noqa: T201  (a CLI: printed results are its interface)

import argparse
import collections
import json
import os
import re

TITLE = re.compile(r"^Title: (.*)$", re.M)
DESCRIPTION = re.compile(r"^Description: (.*?)\n\n(?:Extract|Return)", re.M | re.S)


def normalize(text):
    return re.sub(r"\W+", " ", (text or "").lower()).strip()


def grams(text, n=5):
    text = normalize(text)
    return {text[i : i + n] for i in range(max(1, len(text) - n + 1))}


def jaccard(a, b):
    return len(a & b) / len(a | b) if a and b else 0.0


def read_lines(path):
    with open(path) as f:
        return f.readlines()


def offer_text(row):
    """(title, description) of a PAVE row or of a chat row's user turn."""
    if "messages" not in row:
        return row["input_title"] or "", row["input_description"] or ""
    user = next(m["content"] for m in row["messages"] if m["role"] == "user")
    title, description = TITLE.search(user), DESCRIPTION.search(user)
    return title.group(1) if title else "", description.group(1) if description else ""


class EvalIndex:
    def __init__(self, rows):
        self.rows = rows
        self.ids = {r["id"] for r in rows}
        self.titles = {normalize(r["input_title"]): r["id"] for r in rows}
        self.text = [grams(f"{r['input_title']} {(r['input_description'] or '')[:2000]}") for r in rows]
        self.title = [grams(r["input_title"]) for r in rows]
        self.inverted = collections.defaultdict(set)
        for i, g in enumerate(self.text):
            for x in g:
                self.inverted[x].add(i)

    def match(self, row, text_limit, title_limit):
        """The eval offer this training row duplicates and why, or None."""
        if row.get("id") in self.ids:
            return row["id"], "same id", 1.0
        title, description = offer_text(row)
        if normalize(title) in self.titles:
            return self.titles[normalize(title)], "same title", 1.0
        g, gt = grams(f"{title} {description[:2000]}"), grams(title)
        shared = collections.Counter(i for x in g for i in self.inverted.get(x, ()))
        for i, _ in shared.most_common(20):
            if (s := jaccard(g, self.text[i])) >= text_limit:
                return self.rows[i]["id"], "text", round(s, 3)
            if (s := jaccard(gt, self.title[i])) >= title_limit:
                return self.rows[i]["id"], "title", round(s, 3)
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", nargs="+", required=True)
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--text", type=float, default=0.7)
    ap.add_argument("--title", type=float, default=0.85)
    args = ap.parse_args()
    index = EvalIndex([json.loads(line) for path in args.eval for line in read_lines(path)])
    os.makedirs(args.out_dir, exist_ok=True)
    report = {
        "eval": [os.path.basename(path) for path in args.eval],
        "thresholds": {"text": args.text, "title": args.title},
        "files": {},
    }
    for path in args.train:
        kept, removed = [], []
        for line in read_lines(path):
            row = json.loads(line)
            hit = index.match(row, args.text, args.title)
            if hit is None:
                kept.append(line)
            else:
                removed.append({"train_id": row.get("id"), "eval_id": hit[0], "reason": hit[1], "similarity": hit[2]})
        with open(os.path.join(args.out_dir, os.path.basename(path)), "w") as f:
            f.writelines(kept)
        report["files"][os.path.basename(path)] = {"rows": len(kept) + len(removed), "removed": removed}
        print(f"{path}: kept {len(kept)}, removed {len(removed)}")
    with open(args.report, "w") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
