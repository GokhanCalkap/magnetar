"""13-gram overlap check between training data and evaluation sets.

Text is normalised (lower case, every run of non-alphanumeric characters becomes one space) and split into words;
an item overlaps an evaluation set when it shares at least one 13-word sequence with any evaluation item. This is the
usual contamination rule (13-gram, as in the GPT-3 and Llama reports), applied to prompts and code alike.

usage:
  dedupe.py index OUT.pkl EVAL.jsonl[@field,field] ...      build the 13-gram index of evaluation items
  dedupe.py check INDEX.pkl DATA.jsonl[@field,...] [--out KEPT.jsonl] [--report REPORT.json]
      prints how many DATA items overlap; writes the non-overlapping items to KEPT.jsonl
Default fields: prompt, ref, docs (whichever exist); for training data give the fields that hold text.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import re

N = 13
_SPLIT = re.compile(r"[^0-9a-z]+")


def words(text: str) -> list[str]:
    return [w for w in _SPLIT.split(text.lower()) if w]


def grams(text: str, n: int = N) -> set[int]:
    w = words(text)
    # a stable 64-bit hash (Python's built-in str hash changes between processes)
    return {int.from_bytes(hashlib.blake2b(" ".join(w[i:i + n]).encode(), digest_size=8).digest(), "little")
            for i in range(len(w) - n + 1)}


def parse(spec: str):
    path, _, fields = spec.partition("@")
    return path, (fields.split(",") if fields else ["prompt", "ref", "docs"])


def item_text(rec: dict, fields) -> str:
    return "\n".join(str(rec[f]) for f in fields if f in rec and rec[f])


def cmd_index(a):
    index: dict[int, str] = {}
    n_items = 0
    for spec in a.evals:
        path, fields = parse(spec)
        for line in open(path, encoding="utf-8"):
            if not line.strip():
                continue
            rec = json.loads(line)
            n_items += 1
            for g in grams(item_text(rec, fields)):
                index.setdefault(g, rec.get("id", path))
    pickle.dump({"n": N, "grams": index, "sources": a.evals}, open(a.out, "wb"))
    print(f"indexed {n_items} evaluation items, {len(index)} distinct {N}-grams")


def cmd_check(a):
    idx = pickle.load(open(a.index, "rb"))
    path, fields = parse(a.data)
    kept, hits, total = [], [], 0
    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        rec = json.loads(line)
        total += 1
        shared = [idx["grams"][g] for g in grams(item_text(rec, fields)) if g in idx["grams"]]
        if shared:
            hits.append({"id": rec.get("id", total - 1), "n_shared": len(shared), "eval_items": sorted(set(shared))[:5]})
        else:
            kept.append(line)
    print(json.dumps({"items": total, "overlapping": len(hits), "kept": len(kept)}))
    if a.out:
        open(a.out, "w", encoding="utf-8").writelines(kept)
    if a.report:
        json.dump({"index_sources": idx["sources"], "data": a.data, "items": total, "overlapping": hits},
                  open(a.report, "w"), indent=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("index"); s.add_argument("out"); s.add_argument("evals", nargs="+")
    s = sp.add_parser("check"); s.add_argument("index"); s.add_argument("data"); s.add_argument("--out")
    s.add_argument("--report")
    a = p.parse_args()
    {"index": cmd_index, "check": cmd_check}[a.cmd](a)
