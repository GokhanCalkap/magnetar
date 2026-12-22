"""Gate G0 (phase 2, prereg/phase2_g0.md): does the right documentation in the prompt raise pass@1 on the
knowledge-gap dev set, on the phase-1 model as served?

Conditions per dev item (paired: same item, same seeds):
  A  the task prompt alone
  B  the task's docs pack, then the task prompt
  C  placebo: the docs pack of another dev task of the same library (no shared API, none of the task's API names in
     it, closest length), in the same wrapper as B

usage (run from the repository root):
  g0.py placebo                       write results/phase2_g0/placebo_map.json (deterministic; committed before the run)
  g0.py sanity [--workers 4]          CPU checks of the scoring path (no model); writes results/phase2_g0/sanity.json
  g0.py render --port P               render one item's A/B/C prompts through the server's chat template and check
                                      them; one short request checks the reasoning-budget path
  g0.py generate --port P --samples 0[,1] [--conds A,B,C] [--workers 3]
                                      raw /completion generations to runs/g0/gen.jsonl (local; resumable)
  g0.py score [--workers 4]           score every generation not yet scored -> runs/g0/score.jsonl (local)
  g0.py analyze [--interim | --samples 0]         metrics, paired stratified bootstrap and the prereg's decision ->
                                      results/phase2_g0/summary.json (or interim.json)
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import random
import re
import sys
import threading
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import harness  # noqa: E402
import sp_options  # noqa: E402

LIBS = ["blender", "python", "pandas", "django"]
MANIFEST = "results/phase2_1c/kgap_manifest.json"
RES = "results/phase2_g0"
RUNS = "runs/g0"
GEN = f"{RUNS}/gen.jsonl"
SCORE = f"{RUNS}/score.jsonl"
CONDS = ["A", "B", "C"]
SEED_BASE = 9000          # sample k uses seed SEED_BASE + k in every condition
N_PREDICT = 16384         # as round 1
MIN_P, BUDGET = 0.05, 12288   # serving profile
SETTINGS = dict(n_predict=N_PREDICT, temperature=1.0, top_p=1.0, top_k=0, cache_prompt=False,
                stop=["<|content_model_end_sampling|>"])
WRAP = ("The following reference documentation may be useful.\n\n<documentation>\n{docs}\n</documentation>\n\n"
        "{prompt}")
BOOT_N, BOOT_SEED = 10000, 20261129
LINE, PASS_LINE = 0.05, 0.05


# ---------------------------------------------------------------- items and prompts
def load_items():
    man = json.load(open(MANIFEST))
    items = {}
    for lib in LIBS:
        for t in harness.load(f"data/kgap/{lib}.jsonl"):
            items[t["id"]] = t
    dev = sorted(i for i, m in man["items"].items() if m["split"] == "dev")
    return items, dev


def leaf(api):
    """The API's last name, or its last two names when the last is short and generic (e.g. 'LightProbe.type')."""
    parts = re.split(r"[.:]", api)
    return parts[-1] if len(parts[-1]) >= 6 or len(parts) == 1 else ".".join(parts[-2:])


def make_placebo(items, dev):
    out = {}
    for i in dev:
        t = items[i]
        names = {leaf(a) for a in t["apis"]}
        cands = []
        for j in dev:
            u = items[j]
            if j == i or u["lib"] != t["lib"] or set(u["apis"]) & set(t["apis"]):
                continue
            if any(n in u["docs"] for n in names):
                continue
            cands.append((abs(len(u["docs"]) - len(t["docs"])), j))
        assert cands, f"no placebo candidate for {i}"
        out[i] = min(cands)[1]
    return out


def prompt_text(items, placebo, i, cond):
    t = items[i]
    if cond == "A":
        return t["prompt"]
    docs = t["docs"] if cond == "B" else items[placebo[i]]["docs"]
    return WRAP.format(docs=docs, prompt=t["prompt"])


def split(content):
    """(thinking, answer or None) from the raw output with special tokens (as scripts/r1_score.py)."""
    think, ans = "", None
    m = re.search(r"<\|content_thinking\|>(.*?)(<\|end_message\|>|$)", content, re.S)
    if m:
        think = m.group(1)
    parts = re.findall(r"<\|content_text\|>(.*?)(?:<\|end_message\|>|$)", content, re.S)
    if parts:
        ans = parts[-1]
    return think, ans


def answer_code(content):
    """The code that is run: the last ```python block of the visible answer; None if there is no answer or no block.
    Code inside the thinking never counts."""
    _, ans = split(content)
    if ans is None:
        return None
    blocks = re.findall(r"```(?:python|py|Python)?[ \t]*\n(.*?)```", ans, re.S)
    return blocks[-1] if blocks else None


def post(url, body, timeout=7200):
    r = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=timeout).read())


def jl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()] if os.path.exists(path) else []


def load_placebo():
    return json.load(open(f"{RES}/placebo_map.json"))["map"]


# ---------------------------------------------------------------- commands
def cmd_placebo(a):
    items, dev = load_items()
    pm = make_placebo(items, dev)
    os.makedirs(RES, exist_ok=True)
    rows = {i: {"placebo": pm[i], "docs_chars": len(items[i]["docs"]), "placebo_chars": len(items[pm[i]]["docs"])}
            for i in dev}
    ratio = [r["placebo_chars"] / r["docs_chars"] for r in rows.values()]
    json.dump({"rule": "same library, dev split, no shared API, none of the task's API names (last name, or last two if "
                       "the last is under 6 chars) in the placebo docs, closest docs length (ties: lowest id)",
               "map": pm, "detail": rows,
               "length_ratio": {"min": min(ratio), "median": sorted(ratio)[len(ratio) // 2], "max": max(ratio)}},
              open(f"{RES}/placebo_map.json", "w"), indent=1)
    print(f"{len(pm)} items; placebo/docs length ratio min {min(ratio):.2f} median "
          f"{sorted(ratio)[len(ratio) // 2]:.2f} max {max(ratio):.2f}")


def cmd_sanity(a):
    """The scoring path must give the right verdict on known answers, in every runtime:
    right    = the reference in a well-formed answer (thinking + visible answer)               -> must pass
    other    = the reference of the placebo task in a well-formed answer (plausible, wrong)    -> must fail
    thinking = the reference only inside the thinking, no visible answer (capped run)          -> must fail
    syntax   = the reference with a syntax error                                               -> must fail
    noblock  = a visible answer with prose and no code block                                   -> must fail"""
    items, dev = load_items()
    pm = load_placebo()

    def wrap(think, ans):
        s = "<|content_thinking|>" + think
        if ans is not None:
            s += "<|end_message|><|content_text|>" + ans + "<|end_message|>"
        return s

    cases = []
    for i in dev:
        t = items[i]
        ref = t["ref"]
        cases += [(i, "right", True, wrap("Let me think.\n```python\nprint(1)\n```\n", "Here:\n```python\n" + ref + "\n```\n")),
                  (i, "other", False, wrap("ok", "```python\n" + items[pm[i]]["ref"] + "\n```")),
                  (i, "thinking", False, wrap("```python\n" + ref + "\n```\n", None)),
                  (i, "syntax", False, wrap("ok", "```python\n" + ref + "\n)(\n```")),
                  (i, "noblock", False, wrap("ok", "Use the new API as described."))]

    def one(c):
        i, kind, want, content = c
        code = answer_code(content)
        r = harness.run(items[i], code) if code is not None else {"ok": False, "error": "no code"}
        return {"id": i, "lib": items[i]["lib"], "kind": kind, "want": want, "got": bool(r["ok"]),
                "error": r.get("error")}

    with cf.ThreadPoolExecutor(a.workers) as ex:
        rows = list(ex.map(one, cases))
    bad = [r for r in rows if r["got"] != r["want"]]
    summ = {}
    for lib in LIBS:
        for kind in ("right", "other", "thinking", "syntax", "noblock"):
            rr = [r for r in rows if r["lib"] == lib and r["kind"] == kind]
            summ[f"{lib}/{kind}"] = f"{sum(r['got'] == r['want'] for r in rr)}/{len(rr)}"
    os.makedirs(RES, exist_ok=True)
    json.dump({"n_cases": len(rows), "n_wrong_verdict": len(bad), "by_lib_kind": summ, "wrong": bad},
              open(f"{RES}/sanity.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))
    print(f"{len(rows) - len(bad)}/{len(rows)} verdicts as expected")
    sys.exit(1 if bad else 0)


def cmd_render(a):
    """Render the three prompts of the dev item with the longest docs packs and check them; check the budget path."""
    items, dev = load_items()
    pm = load_placebo()
    base = f"http://127.0.0.1:{a.port}"
    i = max(dev, key=lambda x: len(items[x]["docs"]) + len(items[pm[x]]["docs"]))
    out, ok = {}, True
    for c in CONDS:
        p = post(base + "/apply-template", {"messages": [{"role": "user", "content": prompt_text(items, pm, i, c)}]})["prompt"]
        n = len(post(base + "/tokenize", {"content": p, "add_special": False, "parse_special": True})["tokens"])
        has_own, has_plc = items[i]["docs"][:200] in p, items[pm[i]]["docs"][:200] in p
        good = items[i]["prompt"] in p and has_own == (c == "B") and has_plc == (c == "C") and n + N_PREDICT <= 32768
        ok &= good
        out[c] = {"tokens": n, "has_task_docs": has_own, "has_placebo_docs": has_plc, "ok": good, "prompt": p}
    # the budget path: a tiny budget must force the budget message and a visible answer (as the serving-profile check)
    sp = argparse.Namespace(min_p=MIN_P, budget=64, budget_message=sp_options.BUDGET_MESSAGE)
    r = post(base + "/completion", dict(SETTINGS, **sp_options.fields(sp), prompt=out["A"]["prompt"], seed=1,
                                        n_predict=1500))
    bud = {"message_seen": sp_options.BUDGET_MESSAGE.strip() in r["content"],
           "has_answer": "<|content_text|>" in r["content"], "tokens": r["tokens_predicted"]}
    ok &= bud["message_seen"] and bud["has_answer"]
    os.makedirs(RES, exist_ok=True)
    json.dump({"item": i, "placebo": pm[i], "ok": ok, "conditions": out, "budget_check": bud},
              open(f"{RES}/render_check.json", "w"), indent=1)
    print("budget check:", bud)
    print(f"render check on {i}: " + ", ".join(f"{c} {out[c]['tokens']} tok ok={out[c]['ok']}" for c in CONDS))
    sys.exit(0 if ok else 1)


def cmd_generate(a):
    items, dev = load_items()
    pm = load_placebo()
    base = f"http://127.0.0.1:{a.port}"
    sp = argparse.Namespace(min_p=MIN_P, budget=BUDGET, budget_message=sp_options.BUDGET_MESSAGE)
    extra = sp_options.fields(sp)
    os.makedirs(RUNS, exist_ok=True)
    done = {(r["id"], r["cond"], r["sample"]) for r in jl(GEN)}
    # sample-major; within a sample the three conditions of an item run next to each other, items in a fixed
    # shuffled order, so that conditions see the same server state and libraries are spread over the night
    order = dev[:]
    random.Random(7).shuffle(order)
    conds = a.conds.split(",")
    jobs = [(i, c, k) for k in map(int, a.samples.split(",")) for i in order for c in conds if (i, c, k) not in done]
    lock = threading.Lock()
    print(f"{len(jobs)} jobs", flush=True)

    def run(job):
        i, c, k = job
        prompt = post(base + "/apply-template",
                      {"messages": [{"role": "user", "content": prompt_text(items, pm, i, c)}]})["prompt"]
        body = dict(SETTINGS, **extra, prompt=prompt, seed=SEED_BASE + k)
        t0 = time.time()
        r = post(base + "/completion", body)
        rec = {"id": i, "lib": items[i]["lib"], "cond": c, "sample": k, "seed": SEED_BASE + k,
               "content": r["content"], "tokens_predicted": r["tokens_predicted"],
               "tokens_prompt": r.get("tokens_evaluated"), "stop_type": r.get("stop_type"),
               "gen_tok_s": r["timings"]["predicted_per_second"], "wall_s": round(time.time() - t0, 1)}
        with lock:
            with open(GEN, "a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"{time.strftime('%H:%M:%S')} {i} {c} s{k} tok={rec['tokens_predicted']} stop={rec['stop_type']} "
                  f"{rec['gen_tok_s']:.1f} tok/s", flush=True)

    with cf.ThreadPoolExecutor(a.workers) as ex:
        for f in [ex.submit(run, j) for j in jobs]:
            f.result()
    print("GENERATE_DONE", flush=True)


def cmd_score(a):
    items, _ = load_items()
    done = {(r["id"], r["cond"], r["sample"]) for r in jl(SCORE)}
    todo = [r for r in jl(GEN) if (r["id"], r["cond"], r["sample"]) not in done]
    msg = sp_options.BUDGET_MESSAGE.strip()

    def one(r):
        think, ans = split(r["content"])
        code = answer_code(r["content"])
        res = harness.run(items[r["id"]], code) if code is not None else {"ok": False, "error": "no code", "stage": None}
        return {"id": r["id"], "lib": r["lib"], "cond": r["cond"], "sample": r["sample"], "pass": bool(res["ok"]),
                "error": res.get("error"), "stage": res.get("stage"), "tokens": r["tokens_predicted"],
                "tokens_prompt": r["tokens_prompt"], "has_answer": ans is not None, "has_code": code is not None,
                "budget_hit": msg in r["content"], "capped": r["stop_type"] == "limit"}

    with cf.ThreadPoolExecutor(a.workers) as ex:
        rows = list(ex.map(one, todo))
    with open(SCORE, "a", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print(f"scored {len(rows)} new generations ({sum(r['pass'] for r in rows)} pass)")


def boot(diff_by_lib, n=BOOT_N, seed=BOOT_SEED):
    """Percentile interval of the pooled mean of per-item differences, items resampled within each library."""
    rng = random.Random(seed)
    tot = sum(len(v) for v in diff_by_lib.values())
    means = []
    for _ in range(n):
        s = 0.0
        for v in diff_by_lib.values():
            s += sum(v[rng.randrange(len(v))] for _ in range(len(v)))
        means.append(s / tot)
    means.sort()
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def cmd_analyze(a):
    items, dev = load_items()
    rows = jl(SCORE)
    if a.interim:
        rows = [r for r in rows if r["sample"] == 0]
    elif a.samples:
        # Amendment 1 (post-hoc, prereg/phase2_g0.md): the run was stopped after the interim look; the decision
        # is then computed on the complete samples only
        keep = set(map(int, a.samples.split(",")))
        rows = [r for r in rows if r["sample"] in keep]
    by = {}
    for r in rows:
        by.setdefault((r["id"], r["cond"]), []).append(r)
    # every item must have the same set of samples within a condition (conditions may differ: sample 2 is A and B)
    samples = {c: sorted({r["sample"] for r in rows if r["cond"] == c}) for c in CONDS}
    bad = [(i, c) for i in dev for c in CONDS if sorted(r["sample"] for r in by.get((i, c), [])) != samples[c]]
    assert not bad, f"incomplete or duplicated samples: {bad[:5]} ... ({len(bad)})"
    p = {(i, c): sum(r["pass"] for r in by[(i, c)]) / len(by[(i, c)]) for i in dev for c in CONDS}
    out = {"samples": samples, "n_items": len(dev), "n_generations": len(rows)}

    def block(ids):
        d = {}
        for c in CONDS:
            d[f"pass1_{c}"] = sum(p[(i, c)] for i in ids) / len(ids)
            rr = [r for i in ids for r in by[(i, c)]]
            d[f"tokens_mean_{c}"] = sum(r["tokens"] for r in rr) / len(rr)
            d[f"budget_hit_{c}"] = sum(r["budget_hit"] for r in rr)
            d[f"capped_{c}"] = sum(r["capped"] for r in rr)
            d[f"no_code_{c}"] = sum(not r["has_code"] for r in rr)
            # runs where the runtime itself gave no verdict (a crash of the runner, not of the answer) or timed out
            d[f"no_verdict_{c}"] = sum(str(r.get("error") or "").startswith(("no result line", "timeout")) for r in rr)
        for x, y in (("B", "A"), ("B", "C"), ("C", "A")):
            dl = {lib: [p[(i, x)] - p[(i, y)] for i in ids if items[i]["lib"] == lib] for lib in LIBS}
            dl = {k: v for k, v in dl.items() if v}
            d[f"{x}-{y}"] = sum(sum(v) for v in dl.values()) / len(ids)
            d[f"{x}-{y}_ci95"] = boot(dl)
            d[f"{x}>{y}_items"] = sum(p[(i, x)] > p[(i, y)] for i in ids)
            d[f"{y}>{x}_items"] = sum(p[(i, y)] > p[(i, x)] for i in ids)
        d["A0_to_B_pos_items"] = sum(p[(i, "A")] == 0 and p[(i, "B")] > 0 for i in ids)
        d["A0_to_B_all_items"] = sum(p[(i, "A")] == 0 and p[(i, "B")] == 1 for i in ids)
        return d

    out["pooled"] = block(dev)
    out["by_lib"] = {lib: block([i for i in dev if items[i]["lib"] == lib]) for lib in LIBS}
    pl = out["pooled"]
    if a.interim:
        stop = pl["B-A"] <= 0
        out["interim_rule"] = "futility only: stop and declare G0 failed if pooled B-A <= 0 after sample 0"
        out["interim_stop"] = stop
        name = "interim.json"
        print("INTERIM_STOP" if stop else "INTERIM_CONTINUE", f"B-A={pl['B-A']:+.3f}")
    else:
        crit = {"B-A >= 0.05": pl["B-A"] >= PASS_LINE, "B-A ci95 lower > 0": pl["B-A_ci95"][0] > 0,
                "B-C ci95 lower > 0": pl["B-C_ci95"][0] > 0}
        out["criteria"] = crit
        # PASS: all three; FAIL: the gain is below the line (B-A < 0.05); UNCLEAR: B-A >= 0.05 but an interval
        # criterion fails (too few items to tell, or the gain is not specific to the right docs)
        out["decision"] = ("PASS" if all(crit.values()) else "FAIL" if not crit["B-A >= 0.05"] else "UNCLEAR")
        name = "summary.json"
        print(out["decision"], json.dumps(crit))
    os.makedirs(RES, exist_ok=True)
    json.dump(out, open(f"{RES}/{name}", "w"), indent=1)
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in pl.items()}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("placebo")
    s = sp.add_parser("sanity"); s.add_argument("--workers", type=int, default=4)
    s = sp.add_parser("render"); s.add_argument("--port", type=int, default=8087)
    s = sp.add_parser("generate"); s.add_argument("--port", type=int, default=8087)
    s.add_argument("--samples", default="0"); s.add_argument("--workers", type=int, default=3)
    s.add_argument("--conds", default="A,B,C")
    s = sp.add_parser("score"); s.add_argument("--workers", type=int, default=4)
    s = sp.add_parser("analyze"); s.add_argument("--interim", action="store_true")
    s.add_argument("--samples", default="", help="analyze only these samples (Amendment 1)")
    a = ap.parse_args()
    {"placebo": cmd_placebo, "sanity": cmd_sanity, "render": cmd_render, "generate": cmd_generate,
     "score": cmd_score, "analyze": cmd_analyze}[a.cmd](a)
