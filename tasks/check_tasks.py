"""Static checks of this folder: schema, ids, duplicates, Python syntax and the counts in README.md.

usage: python check_tasks.py        (runs no task code)

Some tasks use syntax that is new in Python 3.14 and 3.15. On older versions the syntax check is skipped, the rest runs.
"""
import ast
import collections
import json
import os
import re
import sys
import warnings

warnings.simplefilter("ignore")
ROOT = os.path.dirname(os.path.abspath(__file__))
FILES = ["heldout", "dev"]
LISTS, BOOLS = {"apis", "sources"}, {"in_reported_result", "no_argument_task"}
MAY_BE_EMPTY = {"outdated_solution", "setup"}
SYNTAX = sys.version_info >= (3, 15)
problems = []


def fail(*x):
    problems.append(x)
    print("FAIL", *x)


def main():
    rows = {s: [json.loads(x) for x in open(f"{ROOT}/{s}.jsonl", encoding="utf-8")] for s in FILES}
    runtimes = json.load(open(f"{ROOT}/runtimes.json", encoding="utf-8"))
    every = [r for s in FILES for r in rows[s]]
    if not SYNTAX:
        print(f"note: syntax check skipped, it needs Python 3.15 or later (this is {sys.version.split()[0]}); "
              "all other checks run")
    for r in every:
        if list(r) != list(every[0]):
            fail(r["id"], "fields differ")
        for k, v in r.items():
            want = list if k in LISTS else bool if k in BOOLS else str
            if not isinstance(v, want) or (want is str and not v.strip() and k not in MAY_BE_EMPTY):
                fail(r["id"], k, "wrong type or empty")
        if r["runtime"] not in runtimes:
            fail(r["id"], "runtime")
        code = ["setup", "check"] + (["reference_solution", "outdated_solution"] if r["language"] == "python" else [])
        for k in code if SYNTAX else []:
            try:
                ast.parse(r[k])
            except SyntaxError as e:
                fail(r["id"], k, e)
    for k in ("id", "prompt", "reference_solution"):
        if len({re.sub(r"\s+", " ", r[k]).strip() for r in every}) != len(every):
            fail("duplicate", k)
    readme = open(f"{ROOT}/README.md", encoding="utf-8").read()
    count = {s: collections.Counter(r["library"] for r in rows[s]) for s in FILES}
    expected = [f"| {x} | {count['heldout'][x] or ''} | {count['dev'][x] or ''} |" for x in
                sorted(count["heldout"] | count["dev"])]
    expected += [f"| **Total** | **{len(rows['heldout'])}** | **{len(rows['dev'])}** |", every[0]["canary"]]
    for text in expected:
        if text not in readme:
            fail("not found in README.md:", text)
    print({s: len(rows[s]) for s in FILES}, "problems:", len(problems))
    sys.exit(bool(problems))


if __name__ == "__main__":
    main()
