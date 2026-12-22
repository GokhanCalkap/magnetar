"""Why did the table lose to the base model? Failure kinds and API coverage, from the saved score files (no GPU).

  python scripts/kgap/s_failure_analysis.py [--arms base,table] [--out results/phase2_s/analysis_table_vs_base.json]

- failure kinds per arm: no answer / no code / stage:exception type (from runs/s_eval/<arm>/score.jsonl)
- "invented name" failures: AttributeError / ImportError / ModuleNotFoundError / unexpected keyword, with the missing
  name, and whether that name occurs anywhere in the S training texts (data/kgap/s/train/*.jsonl)
- API coverage: per held-out item, the share of identifiers (>= 4 chars) of its `apis` field that occur in the
  training texts; pass@1 per arm in three coverage bins (a crude word match, descriptive only)
"""
import argparse
import collections
import glob
import json
import re
import sys

sys.path.insert(0, "scripts/kgap")
import s_eval  # noqa: E402

NAME = re.compile(r"has no attribute '(\w+)'|cannot import name '(\w+)'|No module named '([\w.]+)'"
                  r"|unexpected keyword argument '(\w+)'")


def load(p):
    return [json.loads(line) for line in open(p, encoding="utf-8")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="base,table")
    ap.add_argument("--out", default="results/phase2_s/analysis_table_vs_base.json")
    a = ap.parse_args()
    arms = a.arms.split(",")
    train = "\n".join(open(f, encoding="utf-8").read() for f in sorted(glob.glob("data/kgap/s/train/*.jsonl")))
    intrain = lambda name: bool(re.search(r"\b" + re.escape(name.split(".")[-1]) + r"\b", train))  # noqa: E731
    out = {"arms": {}}
    passes = {}
    for arm in arms:
        rows = load(f"runs/s_eval/{arm}/score.jsonl")
        kinds, names = collections.Counter(), collections.Counter()
        for x in rows:
            if x["pass"]:
                kinds["pass"] += 1
                continue
            e = x["error"] or ""
            if not x["has_answer"]:
                kinds["no_answer"] += 1
            elif not x["has_code"]:
                kinds["no_code"] += 1
            else:
                m = re.match(r"(\w+)", e)
                kinds[f"{x['stage']}:{m.group(1) if m else ''}"] += 1
            m = NAME.search(e)
            if m:
                names[next(g for g in m.groups() if g)] += 1
        inv = sum(names.values())
        inv_seen = sum(n for k, n in names.items() if intrain(k))
        out["arms"][arm] = {
            "answers": len(rows), "kinds": dict(kinds.most_common()),
            "budget_hit": sum(bool(x["budget_hit"]) for x in rows), "capped": sum(bool(x["capped"]) for x in rows),
            "invented_name_failures": inv, "invented_name_in_training_texts": inv_seen,
            "invented_name_not_in_training_texts": inv - inv_seen,
            "top_names": [[k, n, intrain(k)] for k, n in names.most_common(30)]}
        p = collections.defaultdict(list)
        for x in rows:
            p[x["id"]].append(bool(x["pass"]))
        passes[arm] = p
    items, ids = s_eval.load_items()
    bins = {"coverage<=0.5": [], "0.5<coverage<1": [], "coverage=1": []}
    for i in ids:
        apis = items[i].get("apis") or []
        apis = [apis] if isinstance(apis, str) else apis
        toks = {t for api in apis for t in re.findall(r"[A-Za-z_][A-Za-z0-9_]{3,}", str(api))}
        if not toks:
            continue
        cov = sum(intrain(t) for t in toks) / len(toks)
        key = "coverage<=0.5" if cov <= 0.5 else ("coverage=1" if cov >= 0.999 else "0.5<coverage<1")
        bins[key].append(i)
    out["api_coverage"] = {
        k: {"items": len(v), **{arm: sum(sum(passes[arm][i]) / len(passes[arm][i]) for i in v) / len(v) if v else None
                                for arm in arms}} for k, v in bins.items()}
    json.dump(out, open(a.out, "w", encoding="utf-8"), indent=1)
    print(json.dumps({k: (v if k != "arms" else {arm: {kk: vv for kk, vv in d.items() if kk != "top_names"}
                                                     for arm, d in v.items()}) for k, v in out.items()}, indent=1))


if __name__ == "__main__":
    main()
