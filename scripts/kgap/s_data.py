"""S data pipeline (part 3a): DeepSeek-V4.1-Flash writes small coding
tasks from the official docs of the installed versions, the tasks are verified in the Docker sandbox, DeepSeek
answers them with the docs in context, passing answers are restyled into our model's format (restyle.py round 3
recipe), re-tested, filtered and deduplicated against every evaluation set.

Everything DeepSeek writes (task setup, checks, references, outdated answers, answers) runs only in the sandbox
(scripts/kgap/runtimes/sandbox.json: fresh container, no network, no host mounts).

Inputs: scripts/kgap/s_areas/<area>.json (runtime, fence, version, conventions, example ids) and
data/kgap/s/docs/<area>.jsonl (docs sections; built by scripts/kgap/sdocs_<area>.py).
Outputs: runs/s/<run>/*.jsonl (API records with usage and cost, verification and scores; local) and
data/kgap/s/train/<run>.jsonl (the kept training texts); summaries in results/phase2_p3a/.

Spending: every API record keeps OpenRouter's billed cost; each command stops at its --cap (USD, this command) and
never lets the sum over all runs under runs/s/ pass S_CAP (12 USD for S's API data).

usage (from the repository root; any Python 3.14 env works, `summary` needs `tokenizers`, e.g. kgap-data):
  s_data.py plan --run R --calls N[,area=M...] [--seed 1]  pick docs sections for the task-writing calls
  s_data.py write --run R --cap USD [--effort medium]       task-writing calls (5 tasks per call)
  s_data.py verify --run R [--workers 8]                    in the sandbox: ref passes, empty and old fail; dedupe
  s_data.py answer --run R --cap USD [--k 3] [--effort low] answers with the docs in context
  s_data.py score --run R [--workers 8]                     run the answers in the sandbox
  s_data.py restyle --run R --cap USD                       passing answers -> our model's format (round 3 recipe)
  s_data.py finish --run R [--workers 8]                    re-test, filters, dedupe -> data/kgap/s/train/R.jsonl
  s_data.py summary --run R                                 yields, unit costs, projection to the cap
  s_data.py spent                                           API cost so far (all S runs) and the key's usage
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import glob
import json
import os
import random
import re
import statistics
import sys
import threading
import time
import urllib.error

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import api_pilot  # noqa: E402  (key, request, model, pinned provider)
import dedupe  # noqa: E402
import g0  # noqa: E402
import harness  # noqa: E402
import restyle  # noqa: E402
import sandbox  # noqa: E402
import screen  # noqa: E402

S_CAP = 12.00                      # all S API data
AREAS_DIR = os.path.join(HERE, "s_areas")
DOCS = "data/kgap/s/docs"
HELDOUT = "data/kgap/s/heldout"
TRAIN = "data/kgap/s/train"
RUNS = "runs/s"
RES = "results/phase2_p3a"
TASKS_PER_CALL = 5
MIN_DOCS_CHARS = 2500              # a shorter section gets a second section of the same area
# domain shares, split evenly over each domain's areas
DOMAIN_SHARE = {"web": 0.19, "languages": 0.17, "3d": 0.16, "databases": 0.16, "security": 0.16, "data": 0.16}
# evaluation sets the training data must not overlap (13-gram, prompt and reference answer)
EVAL_SETS = ["data/kgap/blender.jsonl", "data/kgap/python.jsonl", "data/kgap/django.jsonl", "data/kgap/pandas.jsonl",
             "data/kgap/screen/*.jsonl", f"{HELDOUT}/*.jsonl"]
BOILERPLATE_ITEMS = 2              # Amendment 1 (3), S prereg (2): a 13-gram in this many eval items is boilerplate
# the fixed last sentence of every prompt; removed before hashing (S prereg)
FENCE_SENTENCE = re.compile(r"Put the (code|script) in a single ```[\w+#.-]* code block\.?", re.I)
EXAMPLES = "data/kgap/s/examples.jsonl"    # S prereg: the writer's example per area is a verified training task
MAX_THINK = 6000                  # restyling pilot's production filter
# restyling pilot's production filter: source phrases, broader than its criterion 4 (the manual reading also found
# "Documentation lists ...")
SOURCE_PHRASE = re.compile(restyle.PHRASE_LEAK.pattern + r"|\bdocumentation\b|\bdocs\b|\bthe (given|provided) "
                           r"(material|text|docs?|examples?)\b|\bas (shown|described|listed) (above|in the)\b", re.I)


def jl(path):
    return g0.jl(path)


def append(path, rec):
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def rdir(run):
    d = f"{RUNS}/{run}"
    os.makedirs(d, exist_ok=True)
    return d


def areas():
    out = {}
    for p in sorted(glob.glob(os.path.join(AREAS_DIR, "*.json"))):
        a = json.load(open(p, encoding="utf-8"))
        out[a["area"]] = a
    return out


def docs(area):
    return jl(f"{DOCS}/{area}.jsonl")


def cost(rec):
    return (rec.get("usage") or {}).get("cost") or 0.0


def spent_all():
    return sum(cost(r) for p in glob.glob(f"{RUNS}/*/*.jsonl") for r in jl(p))


class Budget:
    """Stops a command at its own cap and at the S cap over all runs."""
    def __init__(self, cap):
        self.lock = threading.Lock()
        self.base = spent_all()
        self.cmd = 0.0
        self.cap = cap
        self.stop = False
        print(f"S spending so far {self.base:.4f} USD (S cap {S_CAP}); this command's cap {cap:.2f} USD", flush=True)

    def add(self, usd):
        with self.lock:
            self.cmd += usd
            if self.cmd >= self.cap or self.base + self.cmd >= S_CAP:
                self.stop = True


def call(body, tries=4):
    """One chat completion; returns (message dict or None, record fields)."""
    t0 = time.time()
    err = None
    for attempt in range(tries):
        try:
            r = api_pilot.req("POST", "/chat/completions", body)
            if "error" in r:
                raise RuntimeError(json.dumps(r["error"])[:300])
            ch = r["choices"][0]
            return ch["message"], {"finish": ch.get("finish_reason"), "provider": r.get("provider"),
                                   "usage": r.get("usage"), "wall_s": round(time.time() - t0, 1)}
        except (urllib.error.HTTPError, urllib.error.URLError, RuntimeError, TimeoutError, KeyError) as e:
            err = (e.read().decode() if isinstance(e, urllib.error.HTTPError) else str(e))[:300]
            time.sleep(5 * (attempt + 1))
    return None, {"error": err, "wall_s": round(time.time() - t0, 1)}


def body(prompt, max_tokens, effort, temperature=1.0, seed=1):
    return {"model": api_pilot.MODEL, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": temperature, "seed": seed, "reasoning": {"effort": effort}, "usage": {"include": True},
            "provider": api_pilot.PROVIDER}


def run_parallel(jobs, fn, workers):
    with cf.ThreadPoolExecutor(workers) as ex:
        for f in [ex.submit(fn, j) for j in jobs]:
            f.result()


# ------------------------------------------------------------------------------------------------ plan
def cmd_plan(a):
    ar = areas()
    rng = random.Random(a.seed)
    spec = a.calls.split(",")
    n_default = int(spec[0])
    per = {x.split("=")[0]: int(x.split("=")[1]) for x in spec[1:]}
    out = f"{rdir(a.run)}/plan.jsonl"
    if os.path.exists(out):
        sys.exit(f"{out} exists; a plan is fixed once written")
    used = {s for p in glob.glob(f"{RUNS}/*/plan.jsonl") for r in jl(p) for s in r["sections"]}
    rows = []
    for name, area in ar.items():
        secs = [s for s in docs(name) if s["id"] not in used]
        rng.shuffle(secs)
        n = per.get(name, n_default)
        if len(secs) < n:
            print(f"warning: {name} has {len(secs)} unused sections for {n} calls")
        for k in range(min(n, len(secs))):
            if not secs:
                break
            s = secs.pop()
            pick = [s["id"]]
            if s.get("kind") == "release-notes":
                # Amendment 1: release notes rarely give exact syntax; pair them with a guide or reference section
                detail = [x for x in secs if x.get("kind") != "release-notes"]
                if detail:
                    secs.remove(detail[-1])
                    pick.append(detail[-1]["id"])
            elif len(s["text"]) < MIN_DOCS_CHARS and secs:
                pick.append(secs.pop()["id"])
            rows.append({"call": f"{name}-{len(rows):04d}", "area": name, "sections": pick})
    for r in rows:
        append(out, r)
    print(f"{len(rows)} calls planned -> {out}")


# ------------------------------------------------------------------------------------------------ write
WRITER = """You write small, verifiable coding tasks that teach a newer library version to a coding model. Below are \
the official documentation of {version} and the conventions of the test runtime. Write {n} tasks.

Rules:
- Ground every task in the documentation below: each task needs at least one API, option, syntax or behaviour that \
this documentation describes and that is new or changed in a recent version, so that a model trained on older \
versions would likely get it wrong. Use only what the documentation states; do not rely on memory for names, \
signatures or behaviour, and do not use APIs the documentation does not show unless they are long-standing basics.
- Each task is a realistic small job a developer would ask for, solvable in about 5 to 60 lines. The {n} tasks cover \
different APIs or aspects of the documentation; never two tasks about the same call.
- The prompt states everything the answer must provide (function name and exact signature, or the shape of the \
query or rule, the inputs and the expected results) so that the check can test it, but it does not give the \
solution away, and it never mentions the documentation. It ends with the sentence: Put the code in a single \
```{fence} code block.
- setup, check, ref and old follow the runtime conventions exactly. The check is strict and deterministic: it tests \
behaviour (results, state, output) on several cases including an edge case, so that a wrong or outdated answer \
fails; it sets ok (and why when ok is False). Helpers and variables of setup and check start with _k.
- ref: a correct, complete answer (code only), as a strong developer would write it.
- old: a plausible answer that a model trained on an older version would write (old API name, removed parameter, \
old default, old syntax); it must fail the check. If no outdated variant exists, the most common wrong attempt.
- The example task below shows the format only: never copy its sentences, its preamble or its code; write each \
prompt in your own words.
- No network, no files outside the working folder, no GPU, no randomness without a fixed seed, under 20 seconds.

Output format: exactly {n} blocks like the one below and nothing else. Field contents are raw text or raw code \
(no ``` fences around them, no JSON). A field may be empty only for setup.

=== TASK ===
--- slug ---
short-kebab-case-name
--- apis ---
comma-separated API names the task is about
--- change ---
one sentence: what is new or changed, and since which version
--- prompt ---
the task text
--- setup ---
code
--- check ---
code
--- ref ---
code
--- old ---
code
=== END ===

# Runtime conventions ({runtime})
{conventions}

# Example of one task in this runtime (format only; write new tasks about the documentation below)
{example}

# Documentation: {version}
{docs}
"""
FIELDS = ["slug", "apis", "change", "prompt", "setup", "check", "ref", "old"]


def example_block(area):
    """The area's example task(s) in the output format, moved to the sandbox runtime as sandbox.py does."""
    for t in jl(EXAMPLES) if os.path.exists(EXAMPLES) else []:
        if t["area"] == area["area"]:
            parts = ["=== TASK ===", "--- slug ---", re.sub(r"^.*?-\d{4}-\d+-", "", t["id"].split("/")[-1]),
                     "--- apis ---",
                     ", ".join(t["apis"]), "--- change ---", t["change"], "--- prompt ---", t["prompt"],
                     "--- setup ---", t["setup"], "--- check ---", t["check"], "--- ref ---", t["ref"],
                     "--- old ---", t["old"], "=== END ==="]
            return "\n".join(p.strip("\n") for p in parts)
    want = area.get("example_ids") or []
    out = []
    for path in ["data/kgap/blender.jsonl", "data/kgap/python.jsonl", "data/kgap/django.jsonl",
                 *sorted(glob.glob("data/kgap/screen/*.jsonl"))]:
        for t in harness.load(path):
            if t["id"] in want[:1]:
                t = dict(t)
                for k in ("setup", "check"):
                    for x, y in sandbox.PORTS:
                        t[k] = t[k].replace(x, y)
                parts = ["=== TASK ===", "--- slug ---", t["id"].split("/")[-1], "--- apis ---", ", ".join(t["apis"]),
                         "--- change ---", t["change"], "--- prompt ---", t["prompt"], "--- setup ---", t["setup"],
                         "--- check ---", t["check"], "--- ref ---", t["ref"], "--- old ---", t.get("old") or "",
                         "=== END ==="]
                out.append("\n".join(p.strip("\n") for p in parts))
    return "\n\n".join(out) or "(none)"


def parse_tasks(text):
    tasks = []
    for blk in re.findall(r"=== TASK ===\s*\n(.*?)\n=== END ===", text or "", re.S):
        parts = re.split(r"^--- (slug|apis|change|prompt|setup|check|ref|old) ---[ \t]*$", blk, flags=re.M)
        d = {}
        for i in range(1, len(parts) - 1, 2):
            d[parts[i]] = parts[i + 1].strip("\n")
        if all(f in d for f in FIELDS) and all(d[f].strip() for f in FIELDS if f != "setup"):
            # a stray code fence around a field is removed
            for f in ("setup", "check", "ref", "old"):
                m = re.fullmatch(r"\s*```[\w+#.-]*[ \t]*\n(.*?)\n?```\s*", d[f], re.S)
                if m:
                    d[f] = m.group(1)
            tasks.append(d)
    return tasks


def cmd_write(a):
    ar = areas()
    d = rdir(a.run)
    plan = jl(f"{d}/plan.jsonl")
    done = {r["call"] for r in jl(f"{d}/write.jsonl") if r.get("ok")}
    secs = {s["id"]: s for name in ar for s in docs(name)}
    bud = Budget(a.cap)
    lock = threading.Lock()

    def one(p):
        if bud.stop:
            return
        area = ar[p["area"]]
        dtext = "\n\n".join(f"## {secs[s]['title']}\n{secs[s]['text']}" for s in p["sections"])
        prompt = WRITER.format(version=area["version"], n=TASKS_PER_CALL, fence=area["fence"],
                               runtime=area["runtime"], conventions=area["conventions"], example=example_block(area),
                               docs=dtext)
        msg, info = call(body(prompt, a.max_tokens, a.effort, temperature=0.7, seed=a.seed))
        rec = {"call": p["call"], "area": p["area"], "sections": p["sections"], "ok": msg is not None, **info}
        if msg is not None:
            rec["content"] = msg.get("content") or ""
            rec["reasoning_chars"] = len(msg.get("reasoning") or "")
            rec["n_parsed"] = len(parse_tasks(rec["content"]))
        with lock:
            append(f"{d}/write.jsonl", rec)
            bud.add(cost(rec))
            print(f"{time.strftime('%H:%M:%S')} {p['call']} ok={rec['ok']} tasks={rec.get('n_parsed')} "
                  f"out={(rec.get('usage') or {}).get('completion_tokens')} cost={cost(rec):.4f} "
                  f"cmd={bud.cmd:.4f} {rec.get('error', '')[:100]}", flush=True)

    if a.fraction < 1:
        # S prereg stage 1: per area, the first ceil(fraction x its planned calls) calls in plan order
        n_area = {}
        for p in plan:
            n_area[p["area"]] = n_area.get(p["area"], 0) + 1
        seen, part = {}, []
        for p in plan:
            seen[p["area"]] = seen.get(p["area"], 0) + 1
            if seen[p["area"]] <= -(-n_area[p["area"]] * a.fraction // 1):
                part.append(p)
        plan = part
    run_parallel([p for p in plan if p["call"] not in done], one, a.workers)
    print("STOPPED_AT_CAP" if bud.stop else "WRITE_DONE", f"{bud.cmd:.4f} USD", flush=True)


# ------------------------------------------------------------------------------------------------ verify
def candidates(run):
    """Task dicts in the harness format from the write records (last record per call)."""
    ar = areas()
    secs = {s["id"]: s for name in ar for s in docs(name)}
    recs = {r["call"]: r for r in jl(f"{rdir(run)}/write.jsonl") if r.get("ok")}
    out = []
    for c, r in sorted(recs.items()):
        area = ar[r["area"]]
        dtext = "\n\n".join(f"## {secs[s]['title']}\n{secs[s]['text']}" for s in r["sections"])
        for k, t in enumerate(parse_tasks(r["content"])):
            slug = re.sub(r"[^a-z0-9-]+", "-", t["slug"].lower()).strip("-")[:48] or "task"
            prompt = t["prompt"].strip()
            if "```" + area["fence"] not in prompt:
                prompt += f"\n\nPut the code in a single ```{area['fence']} code block."
            out.append({"id": f"s/{run}/{c}-{k}-{slug}", "lib": area["lib"], "version": area["version"],
                        "domain": area["domain"], "runtime": area["runtime"], "fence": area["fence"],
                        "prompt": prompt, "setup": t["setup"], "check": t["check"], "ref": t["ref"],
                        "old": t["old"], "docs": dtext, "apis": [x.strip() for x in t["apis"].split(",") if x.strip()],
                        "change": t["change"].strip(), "area": r["area"], "call": c, "sections": r["sections"]})
    return out


def eval_index():
    """13-gram index of the evaluation sets (prompt and reference answer, each field on its own).

    Trial Amendment 1: boilerplate is not overlap. Ignored are 13-grams found in BOILERPLATE_ITEMS or more distinct
    evaluation items (runtime sentences, the fence sentence) and 13-grams of any area's runtime conventions (the
    task writer is given them). Fields are hashed separately, so no 13-gram spans the end of one field and the
    start of the next. S prereg: the fixed fence sentence is removed before hashing."""
    occ = {}
    for spec in EVAL_SETS:
        for p in sorted(glob.glob(spec)):
            for t in jl(p):
                for f in ("prompt", "ref"):
                    for g in dedupe.grams(FENCE_SENTENCE.sub(" ", t.get(f) or "")):
                        occ.setdefault(g, set()).add(t["id"])
    ignore = set()
    for a in areas().values():
        ignore |= dedupe.grams(a["conventions"])
    return {g: min(ids) for g, ids in occ.items() if len(ids) < BOILERPLATE_ITEMS and g not in ignore}


def overlap(idx, *texts):
    """Evaluation items sharing a 13-gram with any of the texts (each text hashed on its own)."""
    return sorted({idx[g] for text in texts for g in dedupe.grams(FENCE_SENTENCE.sub(" ", text or "")) if g in idx})


def cmd_refilter(a):
    """S prereg: re-apply the current overlap filter to a run's verification records (the sandbox outcomes of the
    reference, the empty and the outdated answer do not change). The previous file is kept as verify_<tag>.jsonl."""
    d = rdir(a.run)
    src = f"{d}/verify.jsonl"
    rows = jl(src)
    bak = f"{d}/verify_{a.tag}.jsonl"
    if os.path.exists(bak):
        sys.exit(f"{bak} exists")
    os.replace(src, bak)
    idx = eval_index()
    for r in rows:
        ov = overlap(idx, r["task"]["prompt"], r["task"]["ref"])
        r["eval_overlap"] = ov[:5]
        r["kept"] = bool(r["ref_ok"] and r["empty_ok"] is False and r["old_ok"] is False and not ov)
        append(src, r)
    print(f"{a.run}: kept {sum(r['kept'] for r in rows)} of {len(rows)} (before: "
          f"{sum(r['kept'] for r in jl(bak))})")


def cmd_examples(a):
    """S prereg: one writer example per area, a verified training task (never an evaluation item), so that copied
    wording is harmless. Rule: kept tasks of the given runs, preferring tasks whose answers were all scored and
    passed, then the shortest prompt + setup + check + ref + old."""
    if os.path.exists(EXAMPLES):
        sys.exit(f"{EXAMPLES} exists; examples are fixed once written")
    passed = {}
    for run in a.runs.split(","):
        for r in jl(f"{rdir(run)}/answer_score.jsonl"):
            passed.setdefault(r["id"], []).append(r["pass"])
    best = {}
    for run in a.runs.split(","):
        for r in jl(f"{rdir(run)}/verify.jsonl"):
            if not r["kept"]:
                continue
            t = r["task"]
            ok = passed.get(r["id"])
            key = (0 if ok and all(ok) else 1, sum(len(t[f]) for f in ("prompt", "setup", "check", "ref", "old")))
            if r["area"] not in best or key < best[r["area"]][0]:
                best[r["area"]] = (key, t)
    os.makedirs(os.path.dirname(EXAMPLES), exist_ok=True)
    for area in sorted(best):
        append(EXAMPLES, best[area][1])
        print(area, best[area][1]["id"])
    missing = sorted(set(areas()) - set(best))
    print("no training example (falls back to the evaluation example):", missing)


def cmd_verify(a):
    d = rdir(a.run)
    cands = candidates(a.run)
    done = {r["id"] for r in jl(f"{d}/verify.jsonl")}
    todo = [t for t in cands if t["id"] not in done]
    idx = eval_index()
    print(f"{len(cands)} candidates, {len(todo)} to verify; eval index {len(idx)} 13-grams", flush=True)
    lock = threading.Lock()

    def one(t):
        harness.validate([t])
        r = harness.run(t, t["ref"])
        e = harness.run(t, "") if r["ok"] else {"ok": None}
        o = harness.run(t, t["old"]) if r["ok"] and not e["ok"] else {"ok": None}
        ov = overlap(idx, t["prompt"], t["ref"])
        rec = {"id": t["id"], "area": t["area"], "ref_ok": r["ok"], "ref_error": r.get("error"),
               "empty_ok": e["ok"], "old_ok": o["ok"], "old_error": o.get("error"), "eval_overlap": ov[:5],
               "ref_seconds": r.get("seconds"),
               "kept": bool(r["ok"] and e["ok"] is False and o["ok"] is False and not ov), "task": t}
        with lock:
            append(f"{d}/verify.jsonl", rec)
            print(f"{'KEEP' if rec['kept'] else 'DROP'} {t['id']} ref={r['ok']} empty={e['ok']} old={o['ok']} "
                  f"overlap={len(ov)} {(r.get('error') or '')[:120]}", flush=True)

    run_parallel(todo, one, a.workers)
    rows = jl(f"{d}/verify.jsonl")
    print(f"kept {sum(r['kept'] for r in rows)} of {len(rows)}")


def kept_tasks(run):
    return {r["id"]: r["task"] for r in jl(f"{rdir(run)}/verify.jsonl") if r["kept"]}


# ------------------------------------------------------------------------------------------------ answer, score
def cmd_answer(a):
    d = rdir(a.run)
    tasks = kept_tasks(a.run)
    done = {(r["id"], r["sample"]) for r in jl(f"{d}/answer.jsonl") if r.get("ok")}
    jobs = [(i, k) for k in range(a.k) for i in sorted(tasks) if (i, k) not in done]
    bud = Budget(a.cap)
    lock = threading.Lock()
    print(f"{len(jobs)} answer jobs", flush=True)

    def one(job):
        i, k = job
        if bud.stop:
            return
        t = tasks[i]
        msg, info = call(body(g0.WRAP.format(docs=t["docs"], prompt=t["prompt"]), a.max_tokens, a.effort,
                              temperature=1.0, seed=api_pilot.SEED_BASE + k))
        rec = {"id": i, "area": t["area"], "sample": k, "ok": msg is not None, **info}
        if msg is not None:
            rec.update(content=msg.get("content") or "", reasoning=msg.get("reasoning") or "")
        with lock:
            append(f"{d}/answer.jsonl", rec)
            bud.add(cost(rec))
            u = rec.get("usage") or {}
            print(f"{time.strftime('%H:%M:%S')} {i} s{k} ok={rec['ok']} out={u.get('completion_tokens')} "
                  f"cost={cost(rec):.5f} cmd={bud.cmd:.4f} {rec.get('error', '')[:100]}", flush=True)

    run_parallel(jobs, one, a.workers)
    print("STOPPED_AT_CAP" if bud.stop else "ANSWER_DONE", f"{bud.cmd:.4f} USD", flush=True)


def answers(run):
    """Last successful record per (id, sample)."""
    out = {}
    for r in jl(f"{rdir(run)}/answer.jsonl"):
        if r.get("ok"):
            out[(r["id"], r["sample"])] = r
    return out


def cmd_score(a):
    d = rdir(a.run)
    tasks = kept_tasks(a.run)
    done = {(r["id"], r["sample"]) for r in jl(f"{d}/answer_score.jsonl")}
    todo = [r for key, r in sorted(answers(a.run).items()) if key not in done]
    lock = threading.Lock()

    def one(r):
        t = tasks[r["id"]]
        code = screen.answer_code(api_pilot.as_content(r), t["fence"])
        res = harness.run(t, code) if code is not None else {"ok": False, "error": "no code"}
        u = r.get("usage") or {}
        row = {"id": r["id"], "area": r["area"], "sample": r["sample"], "pass": bool(res["ok"]),
               "error": res.get("error"), "has_code": code is not None, "finish": r.get("finish"),
               "tokens": u.get("completion_tokens"),
               "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
               "code": code}
        with lock:
            append(f"{d}/answer_score.jsonl", row)

    run_parallel(todo, one, a.workers)
    rows = jl(f"{d}/answer_score.jsonl")
    print(f"{sum(r['pass'] for r in rows)} of {len(rows)} answers pass")


# ------------------------------------------------------------------------------------------------ restyle
def cmd_restyle(a):
    d = rdir(a.run)
    tasks = kept_tasks(a.run)
    ans = answers(a.run)
    passing = [r for r in jl(f"{d}/answer_score.jsonl") if r["pass"]]
    done = {(r["id"], r["sample"]) for r in jl(f"{d}/restyle.jsonl") if r.get("ok")}
    todo = [r for r in passing if (r["id"], r["sample"]) not in done]
    sitems, _ = screen.load_items()
    examples = restyle.load_examples(sitems)
    bud = Budget(a.cap)
    lock = threading.Lock()
    print(f"{len(todo)} restyle jobs", flush=True)

    def one(sc):
        if bud.stop:
            return
        i, k = sc["id"], sc["sample"]
        t, ar_ = tasks[i], ans[(i, k)]
        target = restyle.target_len(ar_.get("reasoning"))
        msg = restyle.user_message({i: t}, examples, i, ar_, sc["code"], t["fence"], 3).replace(
            "Write the target model's thinking for this task now.",
            "Write the target model's thinking for this task now, between <thinking> and </thinking>.")
        b = body(msg, 6000, "none", temperature=0.7, seed=1)
        rec = {"id": i, "area": t["area"], "sample": k, "form_retries": 0, "cost_total": 0.0}
        for attempt in range(3):
            m, info = call(b)
            if m is None:
                rec.update(ok=False, **info)
                break
            rec["cost_total"] += cost(info)
            content = (m.get("content") or "").strip()
            th = restyle.parse_output(content, sc["code"], 3, target)
            if th is None and rec["form_retries"] < 1:
                rec["form_retries"] += 1
                b = dict(b, messages=b["messages"] + [
                    {"role": "assistant", "content": content},
                    {"role": "user", "content": "That breaks the required form. Give only the thinking between "
                                                "<thinking> and </thinking>, in plain text with no code block and "
                                                f"without the final program. It must be at least {int(0.8 * target)}"
                                                " characters long."}])
                continue
            rec.update(ok=th is not None, thinking=th or "", finish=info.get("finish"), provider=info.get("provider"),
                       target=target, **({} if th is not None else {"error": "form broken after retry"}))
            break
        rec["usage"] = {"cost": rec["cost_total"]}
        with lock:
            append(f"{d}/restyle.jsonl", rec)
            bud.add(rec["cost_total"])
            print(f"{time.strftime('%H:%M:%S')} {i} s{k} ok={rec.get('ok')} chars={len(rec.get('thinking', ''))} "
                  f"cost={rec['cost_total']:.5f} cmd={bud.cmd:.4f} {rec.get('error', '')[:80]}", flush=True)

    run_parallel(todo, one, a.workers)
    print("STOPPED_AT_CAP" if bud.stop else "RESTYLE_DONE", f"{bud.cmd:.4f} USD", flush=True)


# ------------------------------------------------------------------------------------------------ finish
def cmd_finish(a):
    d = rdir(a.run)
    tasks = kept_tasks(a.run)
    codes = {(r["id"], r["sample"]): r["code"] for r in jl(f"{d}/answer_score.jsonl") if r["pass"]}
    recs = {}
    for r in jl(f"{d}/restyle.jsonl"):
        if r.get("ok"):
            recs[(r["id"], r["sample"])] = r
    idx = eval_index()

    def one(key):
        i, k = key
        t, r = tasks[i], recs[key]
        raw = restyle.assemble(r["thinking"], codes[key], t["fence"])
        res = harness.run(t, screen.answer_code(raw, t["fence"]))
        th = r["thinking"]
        reasons = []
        if not res["ok"]:
            reasons.append("re-test failed")
        if len(th) > MAX_THINK:
            reasons.append("too long")
        if SOURCE_PHRASE.search(th):
            reasons.append("source phrase: " + SOURCE_PHRASE.search(th).group(0))
        ov = overlap(idx, t["prompt"], th, codes[key])
        if ov:
            reasons.append("eval overlap: " + ", ".join(ov[:3]))
        return {"id": i, "sample": k, "area": t["area"], "kept": not reasons, "reasons": reasons, "chars": len(th),
                "raw": raw}

    with cf.ThreadPoolExecutor(a.workers) as ex:
        rows = list(ex.map(one, sorted(recs)))
    os.makedirs(TRAIN, exist_ok=True)
    with open(f"{d}/finish.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps({k: v for k, v in r.items() if k != "raw"}) + "\n")
    with open(f"{TRAIN}/{a.run}.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            if r["kept"]:
                t = tasks[r["id"]]
                f.write(json.dumps({"id": f"{r['id']}#s{r['sample']}", "task_id": r["id"], "sample": r["sample"],
                                    "area": t["area"], "domain": t["domain"], "lib": t["lib"],
                                    "version": t["version"], "fence": t["fence"], "prompt": t["prompt"],
                                    "docs": t["docs"], "sections": t["sections"], "text": r["raw"]},
                                   ensure_ascii=False) + "\n")
    print(f"kept {sum(r['kept'] for r in rows)} of {len(rows)} restyled texts -> {TRAIN}/{a.run}.jsonl")


# ------------------------------------------------------------------------------------------------ summary
def cmd_summary(a):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(TOKENIZER)
    d = rdir(a.run)
    ar = areas()
    plan = jl(f"{d}/plan.jsonl")
    wr = jl(f"{d}/write.jsonl")
    ver = jl(f"{d}/verify.jsonl")
    ans = jl(f"{d}/answer.jsonl")
    sc = jl(f"{d}/answer_score.jsonl")
    rs = jl(f"{d}/restyle.jsonl")
    fin = jl(f"{d}/finish.jsonl")
    train = jl(f"{TRAIN}/{a.run}.jsonl")
    ntok = [len(tok.encode(r["text"]).ids) for r in train]
    c_write, c_ans, c_rs = sum(map(cost, wr)), sum(map(cost, ans)), sum(map(cost, rs))
    total = c_write + c_ans + c_rs
    n_final = len(train)

    def by_area(rows, key=None):
        out = {}
        for r in rows:
            if key is None or key(r):
                out[r["area"]] = out.get(r["area"], 0) + 1
        return out

    out = {"run": a.run, "calls_planned": len(plan), "calls_ok": sum(r.get("ok", False) for r in wr),
           "tasks_parsed": sum(r.get("n_parsed") or 0 for r in wr if r.get("ok")),
           "tasks_verified": len(ver), "tasks_kept": sum(r["kept"] for r in ver),
           "verify_drops": {"ref_fails": sum(not r["ref_ok"] for r in ver),
                            "empty_passes": sum(r["ref_ok"] and r["empty_ok"] is True for r in ver),
                            "old_passes": sum(r["ref_ok"] and r["empty_ok"] is False and r["old_ok"] is True
                                              for r in ver),
                            "eval_overlap": sum(bool(r["eval_overlap"]) for r in ver)},
           "answers": len(sc), "answers_pass": sum(r["pass"] for r in sc),
           "answers_truncated": sum(r["finish"] == "length" for r in sc),
           "answer_tokens_mean": statistics.mean([r["tokens"] or 0 for r in sc]) if sc else None,
           "restyled_ok": sum(bool(r.get("ok")) for r in rs), "restyle_calls": len(rs),
           "final_texts": n_final, "finish_drops": {},
           "final_tokens_total": sum(ntok), "final_tokens_mean": statistics.mean(ntok) if ntok else None,
           "final_tokens_median": statistics.median(ntok) if ntok else None,
           "cost_usd": {"write": c_write, "answer": c_ans, "restyle": c_rs, "total": total},
           "by_area": {"tasks_kept": by_area(ver, lambda r: r["kept"]), "tasks_verified": by_area(ver),
                       "answers_pass": by_area(sc, lambda r: r["pass"]), "answers": by_area(sc),
                       "final_texts": by_area(train)},
           "tokenizer": TOKENIZER}
    for r in fin:
        for why in r["reasons"]:
            k = why.split(":")[0]
            out["finish_drops"][k] = out["finish_drops"].get(k, 0) + 1
    if n_final and out["tasks_kept"]:
        per_text = total / n_final
        tok_per_text = sum(ntok) / n_final
        remaining = S_CAP - spent_all()
        out["unit"] = {"usd_per_final_text": per_text, "usd_per_1k_final_tokens": per_text / tok_per_text * 1000,
                       "final_texts_per_kept_task": n_final / out["tasks_kept"],
                       "usd_per_kept_task_all_stages": total / out["tasks_kept"]}
        out["projection"] = {"s_cap_usd": S_CAP, "spent_all_s_runs_usd": spent_all(), "remaining_usd": remaining,
                             "more_final_texts_affordable": int(remaining / per_text),
                             "more_tokens_affordable": int(remaining / per_text * tok_per_text),
                             "more_kept_tasks_affordable": int(remaining / (total / out["tasks_kept"]))}
    os.makedirs(RES, exist_ok=True)
    json.dump(out, open(f"{RES}/summary_{a.run}.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


TOKENIZER = os.path.join(os.environ.get("BASE_HF_DIR", os.path.join("models", "base-hf")), "tokenizer.json")


def cmd_spent(a):
    k = api_pilot.req("GET", "/key")["data"]
    print(json.dumps({"s_runs_usd": round(spent_all(), 4), "s_cap": S_CAP, "key_usage": k.get("usage"),
                      "key_limit": k.get("limit"), "key_remaining": k.get("limit_remaining")}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("plan"); s.add_argument("--run", required=True); s.add_argument("--calls", required=True)
    s.add_argument("--seed", type=int, default=1)
    s = sp.add_parser("write"); s.add_argument("--run", required=True); s.add_argument("--cap", type=float, required=True)
    s.add_argument("--fraction", type=float, default=1.0)
    s.add_argument("--effort", default="medium"); s.add_argument("--max-tokens", type=int, default=32000)
    s.add_argument("--workers", type=int, default=8); s.add_argument("--seed", type=int, default=1)
    s = sp.add_parser("verify"); s.add_argument("--run", required=True); s.add_argument("--workers", type=int, default=8)
    s = sp.add_parser("answer"); s.add_argument("--run", required=True); s.add_argument("--cap", type=float, required=True)
    s.add_argument("--k", type=int, default=3); s.add_argument("--effort", default="low")
    s.add_argument("--max-tokens", type=int, default=12000); s.add_argument("--workers", type=int, default=8)
    s = sp.add_parser("score"); s.add_argument("--run", required=True); s.add_argument("--workers", type=int, default=8)
    s = sp.add_parser("restyle"); s.add_argument("--run", required=True); s.add_argument("--cap", type=float, required=True)
    s.add_argument("--workers", type=int, default=8)
    s = sp.add_parser("finish"); s.add_argument("--run", required=True); s.add_argument("--workers", type=int, default=8)
    s = sp.add_parser("summary"); s.add_argument("--run", required=True)
    sp.add_parser("spent")
    s = sp.add_parser("refilter"); s.add_argument("--run", required=True); s.add_argument("--tag", required=True)
    s = sp.add_parser("examples"); s.add_argument("--runs", required=True)
    a = ap.parse_args()
    {"plan": cmd_plan, "write": cmd_write, "verify": cmd_verify, "answer": cmd_answer, "score": cmd_score,
     "restyle": cmd_restyle, "finish": cmd_finish, "summary": cmd_summary, "spent": cmd_spent,
     "refilter": cmd_refilter, "examples": cmd_examples}[a.cmd](a)
