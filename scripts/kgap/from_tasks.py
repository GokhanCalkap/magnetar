"""Turn tasks/heldout.jsonl into the task files that s_eval.py reads.

  python scripts/kgap/from_tasks.py [--out data/kgap]

The folder holds 125 of the 164 held-out tasks (Blender and Redis are not published). Every task is sent to a container
runtime (runtimes/sandbox.json).
"""
import argparse
import json
import os

FIELDS = {"id": "id", "version": "library_version", "prompt": "prompt", "setup": "setup", "check": "check",
          "ref": "reference_solution", "docs": "docs_pack", "apis": "apis", "domain": "domain", "fence": "language"}
RUNTIME = {"py313": "sbx-py313", "py314": "sbx-py314", "py315": "sbx-py315", "postgres": "sbx-pg",
           "driver": "sbx-driver"}


def convert(row):
    t = {ours: row[theirs] for ours, theirs in FIELDS.items()}
    t["lib"] = row["library"]
    t["runtime"] = RUNTIME[row["runtime"]]
    if row["outdated_solution"]:
        t["old"] = row["outdated_solution"]
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="tasks/heldout.jsonl")
    ap.add_argument("--out", default="data/kgap")
    a = ap.parse_args()
    files = {"blender.jsonl": [], "django.jsonl": [], "python.jsonl": [], "s/heldout/published.jsonl": []}
    for line in open(a.tasks, encoding="utf-8"):
        row = json.loads(line)
        if row.get("in_reported_result", True):
            name = row["library"] + ".jsonl"
            files[name if name in files else "s/heldout/published.jsonl"].append(convert(row))
    for name, tasks in files.items():
        path = os.path.join(a.out, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "x", encoding="utf-8") as f:   # "x": never overwrite existing task files
            f.writelines(json.dumps(t, ensure_ascii=False) + "\n" for t in tasks)
        print(path, len(tasks))


if __name__ == "__main__":
    main()
