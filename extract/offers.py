"""Builds unlabeled WDC-PAVE-shaped offers from WDC product data, keeping out every cluster the benchmark holds.

  python3 extract/offers.py --pave <labeled PAVE jsonl> [...] --gold <WDC_24_GoldStandard.csv> \
      [--sample <lspc sample csv>] [--corpus <lspcV2020.zip>] --catmap <cluster category map json.gz> --out <offers.jsonl>

--corpus adds every offer of the full WDC product corpus that comes from a website the benchmark's offers come from;
--any-site RATE also adds that share of the corpus's other offers in the benchmark's categories, from any website.

An offer gets the attribute names the benchmark annotates for its category, in a fresh random order per offer.
"""

# ruff: noqa: T201  (a CLI: printed results are its interface)

import argparse
import collections
import csv
import gzip
import hashlib
import json
import multiprocessing
import random
import re
import urllib.parse
import zipfile

CATEGORIES = {
    "Computers_and_Accessories": "Computers And Accessories",
    "Home_and_Garden": "Home And Garden",
    "Office_Products": "Office Products",
    "Jewelry": "Jewelry",
    "Grocery_and_Gourmet_Food": "Grocery And Gourmet Food",
}
ENGLISH = {"the", "and", "with", "for", "of", "to", "in", "is", "a"}

# Clusters of the benchmark's categories, set in each scan worker by the pool initializer.
category_clusters = set()


def unescape(text):
    """WDC text keeps the JSON escapes of the crawl (a backslash before quotes and slashes); the benchmark's does not."""
    return text.replace('\\"', '"').replace("\\'", "'").replace("\\/", "/")


def english(text):
    words = re.findall(r"[a-z]+", text.lower())
    if not words or sum(c.isascii() for c in text) < 0.97 * len(text):
        return False
    return sum(w in ENGLISH for w in words) >= max(1, 0.04 * len(words)) or len(words) < 12


def domain(url):
    return urllib.parse.urlparse(url).netloc.lower().removeprefix("www.")


def _set_category_clusters(clusters):
    global category_clusters
    category_clusters = clusters


def _sampled(key, rate):
    return int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8).digest(), "big") < rate * 2**64


def scan_member(job):
    """The offers of one corpus file whose website is in the set, or sampled at rate from the category clusters:
    (id, cluster, title, description, url) tuples."""
    path, member, domains, rate = job
    out = []
    with zipfile.ZipFile(path) as z, z.open(member) as raw, gzip.open(raw, "rt") as f:
        for line in f:
            d = json.loads(line)
            url = d.get("url") or ""
            if domain(url) in domains or (
                rate and d["cluster_id"] in category_clusters and _sampled(f"{d.get('nodeId', '')}@{url}", rate)
            ):
                out.append(
                    (
                        d.get("nodeId", ""),
                        d["cluster_id"],
                        d.get("name") or d.get("title") or "",
                        d.get("description") or "",
                        url,
                    )
                )
    return out


def read_category(path, clusters=None):
    """Cluster id to category label: for the given clusters, or for every cluster of the benchmark's categories."""
    category = {}
    with gzip.open(path, "rt") as f:
        for line in f:
            d = json.loads(line)
            if (
                (d["cluster_id"] in clusters)
                if clusters is not None
                else (d["predicted_CategoryLabel_majority_voted"] in CATEGORIES)
            ):
                category[d["cluster_id"]] = d["predicted_CategoryLabel_majority_voted"]
    return category


def read_lines(path):
    with open(path) as f:
        return f.readlines()


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pave", nargs="+", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--sample")
    ap.add_argument("--corpus")
    ap.add_argument("--catmap", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--any-site", type=float, default=0.0)
    ap.add_argument("--skip", nargs="*", default=[], help="offers files whose titles to leave out")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    csv.field_size_limit(10**9)
    rng = random.Random(args.seed)

    pave = [json.loads(line) for path in args.pave for line in read_lines(path)]
    held_clusters = {int(float(r["cluster_id"])) for r in pave}
    schema = {}
    for r in pave:
        schema.setdefault(r["category"], list(r["target_scores"]))

    rows = [(r["﻿id"], r["cluster_id"], r["CategoryLabel"], r["title"], r["description"]) for r in read_csv(args.gold)]
    extra = []
    if args.sample:
        extra += [(r["id"], int(r["cluster_id"]), r["title"], r["description"]) for r in read_csv(args.sample)]
    if args.corpus:
        domains = {domain(r["url"] if "://" in r["url"] else f"http://{r['url']}") for r in pave if r.get("url")}
        members = [m for m in zipfile.ZipFile(args.corpus).namelist() if m.endswith(".json.gz")]
        clusters = set(read_category(args.catmap)) if args.any_site else set()
        jobs = [(args.corpus, m, domains, args.any_site) for m in members]
        with multiprocessing.Pool(16, _set_category_clusters, (clusters,)) as pool:
            for found in pool.imap_unordered(scan_member, jobs):
                extra += [
                    (f"{oid}@{url}", cluster, title, description) for oid, cluster, title, description, url in found
                ]
        print(len(extra), "corpus offers from", len(domains), "benchmark websites")
    category = read_category(args.catmap, {c for _, c, _, _ in extra})
    rows += [(oid, c, category.get(c, ""), t, d) for oid, c, t, d in extra]

    seen_titles, kept, why = set(), [], collections.Counter()
    for path in args.skip:
        seen_titles |= {json.loads(line)["input_title"].lower() for line in read_lines(path)}
    for oid, cluster, label, title, description in rows:
        title, description = unescape(title or "").strip(), unescape(description or "").strip()[:2000]
        if label not in CATEGORIES:
            why["other category"] += 1
        elif int(float(cluster)) in held_clusters:
            why["benchmark cluster"] += 1
        elif not title or title.lower() in seen_titles:
            why["empty or repeated title"] += 1
        elif not english(f"{title} {description}"):
            why["not English"] += 1
        else:
            seen_titles.add(title.lower())
            names = schema[CATEGORIES[label]][:]
            rng.shuffle(names)
            kept.append(
                {
                    "id": f"wdc-{oid}",
                    "cluster_id": int(float(cluster)),
                    "category": CATEGORIES[label],
                    "input_title": title,
                    "input_description": description,
                    "target_scores": {n: {"n/a": 1} for n in names},
                }
            )
    with open(args.out, "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in kept)
    print(len(kept), "offers kept;", dict(why), collections.Counter(r["category"] for r in kept))


if __name__ == "__main__":
    main()
