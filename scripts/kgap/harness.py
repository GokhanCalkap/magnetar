"""Knowledge-gap task harness (see docs/REPRODUCE.md).

A task is one JSON line in data/kgap/<lib>.jsonl:
  id        "<lib>/<short-name>", unique
  lib       "blender" | "python" | "pandas" | "django"   (picks the runtime below)
  version   the version the task is about ("5.1", "3.15", "3.1", "6.1")
  prompt    what the model sees; ends with the instruction to put the code in one ```python block
  setup     code run before the answer, not shown to the model ("" if none)
  check     code run after the answer in the same namespace; must set the variable `ok` (True / False)
  ref       a reference answer (code only); must pass the check
  docs      the docs pack: reference text for the APIs the task needs (signatures, short descriptions, generic
            usage), written so that it helps without containing the task's solution
  apis      list of the API names the task is about
  change    what is new or changed and since which version (why a model trained earlier may fail)
Optional fields (added in phase 2 step 1, the domain screen):
  domain    "languages" | "3d" | "web" | "databases" | "security" | "data" (the domain the task belongs to)
  runtime   name of the runtime to use (default: lib); built-in names below or any name defined in
            scripts/kgap/runtimes/*.json
  fence     language tag of the code block the model must write (default "python"); the prompt must contain
            "```<fence>"; for non-Python fences the last block with that tag (or an alias) is the answer
  old       a plausible answer written with the old or outdated API; selftest requires that it FAILS

Caveats for task writers: setup, answer and check share one namespace, so a check must not rebind names the answer
defines (prefix check helpers with `_k`); code runs with __name__ == "__main__" but sys.modules["__main__"] is the
runner, so anything found by module lookup (pickling, inspect on classes) must live in a module registered in
sys.modules.

Runtime kinds:
  pyexec    (the four built-in runtimes) setup, answer and check are Python, exec'd in one namespace by the runtime's
            interpreter (RUNNER below)
  driver    for anything that is not plain Python (other languages, databases in Docker, CLIs): setup and check are
            Python, run by the runtime's interpreter in a fresh temporary directory (the cwd, also WORKDIR); the
            model's answer is the string ANSWER (not executed by the harness: the check writes it to a file and
            compiles / runs / queries it as needed). Helpers in the namespace: sh(cmd, timeout=60, input=None,
            cwd=None, env=None) -> subprocess.CompletedProcess (text, stdout and stderr captured, never raises on a
            non-zero exit; returncode -9 on timeout), write(relpath, text) -> absolute path, WORKDIR. The check
            sets `ok`; it may set `why` (a short reason shown when ok is False).
Runtime registry files scripts/kgap/runtimes/<domain>.json: {"name": {"kind": "pyexec" | "driver",
  "cmd": [interpreter, args...], "timeout": seconds, "note": "what it is"}}.
  Sandbox runtimes (part 3a; scripts/kgap/runtimes/sandbox.json) add "image" (a kgap-sbx image built by
  scripts/kgap/sandbox.py), optional "services" (["pg"], ["redis"]: started inside the container on 127.0.0.1, ports
  5432 and 6379, PostgreSQL superuser "postgres" without password), "memory" and "cpus"; "cmd" is then the command
  inside the container. Each run gets a fresh container without network and without host mounts.

Built-in runtimes (CPU only; set KGAP_BLENDER, KGAP_PY315 and KGAP_LIB314 to the interpreters):
  blender  Blender 5.1, background mode, factory settings
  python   CPython 3.15.1 (official NuGet package), isolated mode, standard library only
  pandas   CPython 3.14.5 venv with pandas 3.1.1, numpy 2.5.5, pyarrow 26.0.1
  django   the same venv, Django 6.1.3 (the task's setup configures settings)

usage:
  harness.py selftest FILE.jsonl [--ids a,b] [--workers 4]   each ref must pass, an empty answer must fail
  harness.py score FILE.jsonl ANSWERS.jsonl [--out OUT.jsonl] answers: {"id", "content"} (model text; the last
                                                              ```python block is run)
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import re
import subprocess
import sys
import glob
import tempfile
import threading
import time
import uuid

RUNTIMES = {
    "blender": [os.environ.get("KGAP_BLENDER", "blender"), "-b", "--factory-startup",
                "--python-exit-code", "1", "--python"],
    "python": [os.environ.get("KGAP_PY315", "python3.15"), "-I"],
    "pandas": [os.environ.get("KGAP_LIB314", "python3.14"), "-I"],
    "django": [os.environ.get("KGAP_LIB314", "python3.14"), "-I"],
}
TIMEOUT = {"blender": 120, "python": 60, "pandas": 60, "django": 60}
KIND = {k: "pyexec" for k in RUNTIMES}
DOCKER = {}   # runtimes that run inside a sandbox container: name -> {"image", "services", "memory", "cpus"}
for _rf in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "runtimes", "*.json"))):
    for _name, _spec in json.load(open(_rf, encoding="utf-8")).items():
        assert _name not in RUNTIMES, f"runtime {_name} defined twice ({_rf})"
        RUNTIMES[_name] = _spec["cmd"]
        TIMEOUT[_name] = int(_spec.get("timeout", 120))
        KIND[_name] = _spec.get("kind", "driver")
        if _spec.get("image"):
            DOCKER[_name] = {"image": _spec["image"], "services": _spec.get("services", []),
                             "memory": _spec.get("memory", "2g"), "cpus": str(_spec.get("cpus", 2))}
MARK = "KGAP_RESULT "
FENCE_ALIASES = {"python": ("python", "py"), "javascript": ("javascript", "js", "mjs"),
                 "typescript": ("typescript", "ts"), "bash": ("bash", "sh", "shell"),
                 "powershell": ("powershell", "ps1", "pwsh"), "cpp": ("cpp", "c++", "cxx"),
                 "yaml": ("yaml", "yml"), "rust": ("rust", "rs"), "go": ("go", "golang")}

RUNNER = r'''
import json as _kj, traceback as _kt, sys as _ks
_kres = {"ok": False, "error": None, "stage": None}
_kg = {"__name__": "__main__"}
try:
    for _kstage, _ksrc in (("setup", SETUP), ("answer", ANSWER), ("check", CHECK)):
        _kres["stage"] = _kstage
        exec(compile(_ksrc, "<" + _kstage + ">", "exec"), _kg)
    _kres["ok"] = bool(_kg.get("ok", False))
    _kres["stage"] = "done"
except BaseException as _ke:
    _kres["error"] = "".join(_kt.format_exception_only(type(_ke), _ke)).strip()[-500:]
_ks.stdout.flush()
print("\n''' + MARK + r'''" + _kj.dumps(_kres), flush=True)
'''


DRIVER = r'''
import json as _kj, os as _ko, subprocess as _ksp, traceback as _kt, sys as _ks
WORKDIR = _ko.getcwd()
def sh(cmd, timeout=60, input=None, cwd=None, env=None):
    # stdin goes in as bytes (text-mode pipes on Windows turn LF into CRLF, which breaks bash); output is decoded
    # with universal newlines, as text mode did before
    _in = input.encode("utf-8") if isinstance(input, str) else input
    _d = lambda b: (b or b"").decode("utf-8", "replace").replace(chr(13) + chr(10), chr(10)).replace(chr(13), chr(10))
    try:
        _r = _ksp.run(cmd, capture_output=True, input=_in, timeout=timeout, cwd=cwd or WORKDIR, env=env)
        return _ksp.CompletedProcess(cmd, _r.returncode, _d(_r.stdout), _d(_r.stderr))
    except _ksp.TimeoutExpired as _e:
        return _ksp.CompletedProcess(cmd, -9, _d(_e.stdout), "timeout after %s s" % timeout)
def write(relpath, text):
    _p = _ko.path.join(WORKDIR, relpath)
    _ko.makedirs(_ko.path.dirname(_p) or WORKDIR, exist_ok=True)
    with open(_p, "w", encoding="utf-8", newline="\n") as _f:
        _f.write(text)
    return _p
_kres = {"ok": False, "error": None, "stage": None}
_kg = {"__name__": "__main__", "ANSWER": @@ANSWER@@, "WORKDIR": WORKDIR, "sh": sh, "write": write}
try:
    for _kstage, _ksrc in (("setup", @@SETUP@@), ("check", @@CHECK@@)):
        _kres["stage"] = _kstage
        exec(compile(_ksrc, "<" + _kstage + ">", "exec"), _kg)
    _kres["ok"] = bool(_kg.get("ok", False))
    _kres["stage"] = "done"
    if not _kres["ok"] and _kg.get("why"):
        _kres["error"] = str(_kg["why"])[-500:]
except BaseException as _ke:
    _kres["error"] = "".join(_kt.format_exception_only(type(_ke), _ke)).strip()[-500:]
_ks.stdout.flush()
print("\n''' + MARK + r'''" + _kj.dumps(_kres), flush=True)
'''


def extract_code(text: str, fence: str = "python") -> str:
    """The last ```<fence> (or alias, or bare ```) block of a model answer; the whole text if there is none.
    For "python" this is exactly the unit-1c rule (G0 was scored with it). For other fences, if no block carries the
    tag, the last block of any tag is used."""
    if fence == "python":
        blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", text, flags=re.S)
        return blocks[-1] if blocks else text
    tags = FENCE_ALIASES.get(fence, (fence,))
    allb = re.findall(r"```([\w+#.-]*)[ \t]*\n(.*?)```", text, flags=re.S)
    tagged = [b for t, b in allb if t.lower() in tags]
    if tagged:
        return tagged[-1]
    return allb[-1][1] if allb else text


def run(task: dict, answer: str) -> dict:
    rt = task.get("runtime") or task["lib"]
    if KIND[rt] == "pyexec":
        src = RUNNER.replace("SETUP", json.dumps(task.get("setup", ""))).replace(
            "ANSWER", json.dumps(answer)).replace("CHECK", json.dumps(task["check"]))
    else:
        src = DRIVER.replace("@@SETUP@@", json.dumps(task.get("setup", ""))).replace(
            "@@CHECK@@", json.dumps(task["check"])).replace("@@ANSWER@@", json.dumps(answer))
    if rt in DOCKER:
        return run_docker(rt, src)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        path = os.path.join(td, "kgap_run.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(src)
        cmd = RUNTIMES[rt] + [path]
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONIOENCODING": "utf-8"}
        t0 = time.time()
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                               timeout=TIMEOUT[rt], cwd=td, env=env)
            out = p.stdout
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": "timeout", "stage": None, "seconds": time.time() - t0}
    line = [l for l in out.splitlines() if l.startswith(MARK)]
    if not line:
        return {"ok": False, "error": "no result line: " + (out[-300:] + p.stderr[-300:]).strip(), "stage": None,
                "seconds": time.time() - t0}
    res = json.loads(line[-1][len(MARK):])
    res["seconds"] = round(time.time() - t0, 2)
    return res


def sandbox_exec(image: str, cmd: list, src: str, services=(), memory="2g", cpus="2", timeout=120):
    """Run the script src in a fresh sandbox container: no network, no host mounts (the script is copied in with
    docker cp between create and start), no capabilities, a non-root user, limited memory, CPUs and processes; the
    container is removed afterwards, also on timeout. Services (PostgreSQL, Redis) start inside the container
    (scripts/kgap/docker/sbx-run.sh). Returns (stdout, stderr, returncode), returncode -9 on timeout."""
    name = "kgap-sbx-run-" + uuid.uuid4().hex[:12]
    create = ["docker", "create", "--name", name, "--network", "none", "--cap-drop", "ALL",
              "--security-opt", "no-new-privileges", "--pids-limit", "512", "--memory", memory,
              "--memory-swap", memory, "--cpus", str(cpus), "-e", "KGAP_SERVICES=" + " ".join(services), image] + cmd
    try:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            path = os.path.join(td, "kgap_run.py")
            with open(path, "w", encoding="utf-8", newline="\n") as f:
                f.write(src)
            c = subprocess.run(create, capture_output=True, timeout=120)
            if c.returncode:
                return "", "docker create failed: " + c.stderr.decode("utf-8", "replace")[-300:], -1
            c = subprocess.run(["docker", "cp", path, name + ":/tmp/kgap_run.py"], capture_output=True, timeout=120)
            if c.returncode:
                return "", "docker cp failed: " + c.stderr.decode("utf-8", "replace")[-300:], -1
        # Docker Desktop sometimes misses a container's exit (about 1 run in 100 under parallel load: the process has
        # printed its result and quit, yet the container stays "running" and docker start -a never returns), so the
        # output is read as it comes and the run ends once the result line is in, whether or not the exit is seen
        p = subprocess.Popen(["docker", "start", "-a", name], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        chunks, errs = [], []
        seen = threading.Event()

        def pump(stream, buf, watch):
            for raw in iter(stream.readline, b""):
                buf.append(raw)
                if watch and raw.startswith(MARK.encode()):
                    seen.set()

        th = [threading.Thread(target=pump, args=(p.stdout, chunks, True), daemon=True),
              threading.Thread(target=pump, args=(p.stderr, errs, False), daemon=True)]
        for t in th:
            t.start()
        t_end = time.time() + timeout
        while p.poll() is None and not seen.is_set() and time.time() < t_end:
            time.sleep(0.05)
        if seen.is_set():
            try:
                p.wait(timeout=3)
            except subprocess.TimeoutExpired:
                pass
        timed_out = p.poll() is None and not seen.is_set()
        if p.poll() is None:
            p.kill()
        for t in th:
            t.join(timeout=2)
        out = b"".join(chunks).decode("utf-8", "replace")
        err = b"".join(errs).decode("utf-8", "replace")
        if timed_out:
            return out, "timeout " + err[-300:], -9
        return out, err, p.returncode if p.returncode is not None else 0
    finally:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True)


def run_docker(rt: str, src: str) -> dict:
    d = DOCKER[rt]
    t0 = time.time()
    out, err, rc = sandbox_exec(d["image"], RUNTIMES[rt], src, d["services"], d["memory"], d["cpus"],
                                TIMEOUT[rt] + 15)
    if rc == -9:
        return {"ok": False, "error": "timeout", "stage": None, "seconds": round(time.time() - t0, 2)}
    line = [l for l in out.splitlines() if l.startswith(MARK)]
    if not line:
        return {"ok": False, "error": "no result line: " + (out[-300:] + err[-300:]).strip(), "stage": None,
                "seconds": round(time.time() - t0, 2)}
    res = json.loads(line[-1][len(MARK):])
    res["seconds"] = round(time.time() - t0, 2)
    return res


def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def validate(tasks):
    keys = {"id", "lib", "version", "prompt", "setup", "check", "ref", "docs", "apis", "change"}
    seen = set()
    for t in tasks:
        missing = keys - set(t)
        assert not missing, f"{t.get('id')}: missing {missing}"
        assert t["id"] not in seen, f"duplicate id {t['id']}"
        assert (t.get("runtime") or t["lib"]) in RUNTIMES, f"{t['id']}: unknown runtime"
        fence = t.get("fence", "python")
        assert "```" + fence in t["prompt"], f"{t['id']}: prompt must ask for a ```{fence} block"
        seen.add(t["id"])


def cmd_selftest(a):
    tasks = load(a.file)
    validate(tasks)
    if a.ids:
        want = set(a.ids.split(","))
        tasks = [t for t in tasks if t["id"] in want]
    def one(t):
        r = run(t, t["ref"])
        e = run(t, "")
        o = run(t, t["old"]) if t.get("old") else {"ok": False}
        return t["id"], r, e, o
    bad = 0
    with cf.ThreadPoolExecutor(a.workers) as ex:
        for tid, r, e, o in ex.map(one, tasks):
            good = r["ok"] and not e["ok"] and not o["ok"]
            bad += not good
            print(("PASS " if good else "FAIL ") + tid + ("" if good else f"  ref={r}  empty={e}  old={o}"),
                  flush=True)
    print(f"{len(tasks) - bad}/{len(tasks)} tasks pass the selftest")
    sys.exit(1 if bad else 0)


def cmd_score(a):
    tasks = {t["id"]: t for t in load(a.file)}
    answers = load(a.answers)
    def one(ans):
        t = tasks[ans["id"]]
        r = run(t, extract_code(ans.get("content") or "", t.get("fence", "python")))
        return {**{k: ans[k] for k in ans if k != "content"}, **r}
    with cf.ThreadPoolExecutor(a.workers) as ex:
        rows = list(ex.map(one, answers))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    print(json.dumps({"n": len(rows), "solved": sum(r["ok"] for r in rows)}))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("selftest"); s.add_argument("file"); s.add_argument("--ids"); s.add_argument("--workers", type=int, default=4)
    s = sp.add_parser("score"); s.add_argument("file"); s.add_argument("answers"); s.add_argument("--out")
    s.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    {"selftest": cmd_selftest, "score": cmd_score}[a.cmd](a)
