"""Run answers against the tests of these tasks, each in a fresh container without network.

The tests and the answers are code. Never run them directly on your machine. Build the image first (docker/Dockerfile).

usage:
  python run_tests.py selftest heldout.jsonl [--ids a,b] [--workers 1]
        the reference must pass, an empty answer and the outdated answer must fail
  python run_tests.py score heldout.jsonl answers.jsonl > scores.jsonl
        answers.jsonl: {"id": ..., "content": model text}; the last fenced code block is the answer
"""
import argparse
import concurrent.futures as cf
import json
import os
import re
import subprocess
import sys
import tempfile
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
RUNTIMES = json.load(open(os.path.join(HERE, "runtimes.json"), encoding="utf-8"))
MARK = "KGAP_RESULT "
ALIASES = {"python": ("python", "py"), "rust": ("rust", "rs"), "sql": ("sql",), "yara": ("yara",)}

# "python": setup, answer and check share one namespace. "driver": the answer is the string ANSWER; setup and check
# are Python and use the helpers sh() and write(). In both cases the check sets `ok` (and may set `why`).
SCRIPT = r'''
import json, os, subprocess, sys, traceback
P = json.loads(@@PAYLOAD@@)
WORKDIR = os.getcwd()
def sh(cmd, timeout=60, input=None, cwd=None, env=None):
    data = input.encode("utf-8") if isinstance(input, str) else input
    dec = lambda b: (b or b"").decode("utf-8", "replace").replace("\r\n", "\n")
    try:
        r = subprocess.run(cmd, capture_output=True, input=data, timeout=timeout, cwd=cwd or WORKDIR, env=env)
        return subprocess.CompletedProcess(cmd, r.returncode, dec(r.stdout), dec(r.stderr))
    except subprocess.TimeoutExpired as e:
        return subprocess.CompletedProcess(cmd, -9, dec(e.stdout), "timeout after %s s" % timeout)
def write(relpath, text):
    p = os.path.join(WORKDIR, relpath)
    os.makedirs(os.path.dirname(p) or WORKDIR, exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    return p
res = {"ok": False, "stage": None, "error": None}
g = {"__name__": "__main__"}
stages = [("setup", P["setup"]), ("answer", P["answer"]), ("check", P["check"])]
if P["mode"] == "driver":
    g.update(ANSWER=P["answer"], WORKDIR=WORKDIR, sh=sh, write=write)
    del stages[1]
try:
    for name, src in stages:
        res["stage"] = name
        exec(compile(src, "<" + name + ">", "exec"), g)
    res["ok"], res["stage"] = bool(g.get("ok", False)), "done"
    if not res["ok"] and g.get("why"):
        res["error"] = str(g["why"])[-500:]
except BaseException as e:
    res["error"] = "".join(traceback.format_exception_only(type(e), e)).strip()[-500:]
sys.stdout.flush()
print("\n@@MARK@@" + json.dumps(res), flush=True)
'''


def script(row, answer):
    payload = json.dumps({"setup": row["setup"], "check": row["check"], "answer": answer,
                          "mode": RUNTIMES[row["runtime"]]["mode"]})
    return SCRIPT.replace("@@MARK@@", MARK).replace("@@PAYLOAD@@", repr(payload))


def run(row, answer, image, memory):
    rt = RUNTIMES[row["runtime"]]
    name = "api-tasks-" + uuid.uuid4().hex[:12]
    create = ["docker", "create", "--name", name, "--network", "none", "--cap-drop", "ALL", "--security-opt",
              "no-new-privileges", "--pids-limit", "512", "--memory", memory, "--memory-swap", memory, "--cpus", "2",
              "-e", "KGAP_SERVICES=" + rt["services"], image] + rt["cmd"]
    try:
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "kgap_run.py")
            with open(path, "w", encoding="utf-8", newline="\n") as f:
                f.write(script(row, answer))
            os.chmod(path, 0o644)
            for cmd in (create, ["docker", "cp", path, name + ":/tmp/kgap_run.py"]):
                p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
                if p.returncode:
                    return {"ok": False, "stage": "sandbox", "error": p.stderr[-300:]}
        try:
            p = subprocess.run(["docker", "start", "-a", name], capture_output=True, timeout=rt["timeout"] + 15)
        except subprocess.TimeoutExpired:
            return {"ok": False, "stage": None, "error": "timeout"}
        out = p.stdout.decode("utf-8", "replace")
        lines = [x for x in out.splitlines() if x.startswith(MARK)]
        if not lines:
            return {"ok": False, "stage": None, "error": "no result: " + (out + p.stderr.decode("utf-8", "replace"))[-300:]}
        return json.loads(lines[-1][len(MARK):])
    finally:
        subprocess.run(["docker", "rm", "-f", "-v", name], capture_output=True)


def extract(text, language):
    blocks = re.findall(r"```([\w+#.-]*)[ \t]*\n(.*?)```", text, flags=re.S)
    tagged = [b for t, b in blocks if t.lower() in ALIASES.get(language, (language,))]
    return (tagged or [b for _, b in blocks] or [text])[-1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["selftest", "score"])
    p.add_argument("tasks")
    p.add_argument("answers", nargs="?")
    p.add_argument("--ids")
    p.add_argument("--image", default="api-tasks:1")
    p.add_argument("--memory", default="2g")
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    rows = {r["id"]: r for r in map(json.loads, open(a.tasks, encoding="utf-8"))}
    if a.ids:
        rows = {i: rows[i] for i in a.ids.split(",")}
    if a.command == "selftest":
        def one(r):
            ref = run(r, r["reference_solution"], a.image, a.memory)
            empty = run(r, "", a.image, a.memory)
            old = run(r, r["outdated_solution"], a.image, a.memory) if r["outdated_solution"] else None
            return {"id": r["id"], "ok": ref["ok"] and not empty["ok"] and not (old and old["ok"]),
                    "reference": ref, "empty": empty, "outdated": old}
        jobs = list(rows.values())
    else:
        def one(x):
            r = rows[x["id"]]
            return {"id": x["id"], **run(r, extract(x["content"], r["language"]), a.image, a.memory)}
        jobs = [x for x in map(json.loads, open(a.answers, encoding="utf-8")) if x["id"] in rows]
    good = 0
    with cf.ThreadPoolExecutor(a.workers) as ex:
        for r in ex.map(one, jobs):
            good += r["ok"]
            print(json.dumps(r), flush=True)
    print(f"{good}/{len(jobs)} ok", file=sys.stderr)


if __name__ == "__main__":
    main()
