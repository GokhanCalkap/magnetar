"""Held-out evaluation of the S experiment (prereg/phase2_s_train.md): pass@1 without docs, per arm.

Items: G0's held-out split for blender, django and python (results/phase2_1c/kgap_manifest.json, never used to choose
or tune anything; pandas is left out because S has no pandas data) plus the 90 held-out items of the new S
areas (data/kgap/s/heldout/*.jsonl, written for evaluation only). Condition A: the task prompt alone (no docs), the
condition the table is meant to improve; condition B (docs in the prompt, G0's wrapper) only where the prereg asks for
it. Generation and scoring follow scripts/kgap/screen.py (same settings, seeds, answer extraction and harness).

usage (repository root; a llama-server on --port with the arm's GGUF, started by scripts/kgap/s_eval_run.sh):
  s_eval.py items                                 list the evaluation items and their counts -> stdout
  s_eval.py generate --arm ARM --port 8087 [--conds A] [--samples 0] [--workers 3]
  s_eval.py score --arm ARM [--workers 4]
  s_eval.py summary --arms base,table [--out FILE]
Records: runs/s_eval/ARM/gen.jsonl, score.jsonl (local).
"""
import argparse
import concurrent.futures as cf
import glob
import json
import os
import random
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import g0  # noqa: E402
import harness  # noqa: E402
import screen  # noqa: E402
import sp_options  # noqa: E402

G0_LIBS = ("blender", "django", "python")
RUNS = "runs/s_eval"


def load_items():
    man = json.load(open(g0.MANIFEST))
    items = {}
    for lib in G0_LIBS:
        for t in harness.load(f"data/kgap/{lib}.jsonl"):
            if man["items"].get(t["id"], {}).get("split") == "heldout":
                t.setdefault("domain", {"blender": "3d", "django": "web", "python": "languages"}[lib])
                items[t["id"]] = t
    for path in sorted(glob.glob("data/kgap/s/heldout/*.jsonl")):
        for t in harness.load(path):
            items[t["id"]] = t
    return items, sorted(items)


def cmd_items(a):
    items, ids = load_items()
    from collections import Counter
    print(len(ids), dict(Counter(items[i]["lib"] for i in ids)))


def cmd_generate(a):
    items, ids = load_items()
    base = f"http://127.0.0.1:{a.port}"
    sp = argparse.Namespace(min_p=g0.MIN_P, budget=g0.BUDGET, budget_message=sp_options.BUDGET_MESSAGE)
    extra = sp_options.fields(sp)
    d = os.path.join(RUNS, a.arm)
    os.makedirs(d, exist_ok=True)
    gen = os.path.join(d, "gen.jsonl")
    done = {(r["id"], r["cond"], r["sample"]) for r in g0.jl(gen)}
    order = ids[:]
    random.Random(7).shuffle(order)
    if a.ids:
        keep = set(a.ids.split(","))
        order = [i for i in order if i in keep]
    conds = a.conds.split(",")
    jobs = [(i, c, k) for k in map(int, a.samples.split(",")) for i in order for c in conds if (i, c, k) not in done]
    if a.limit:
        jobs = jobs[: a.limit]
    lock = threading.Lock()
    print(f"{a.arm}: {len(jobs)} jobs", flush=True)

    def run(job):
        i, c, k = job
        prompt = screen.post(base + "/apply-template",
                             {"messages": [{"role": "user", "content": screen.prompt_text(items, i, c)}]})["prompt"]
        body = dict(g0.SETTINGS, **extra, prompt=prompt, seed=g0.SEED_BASE + k)
        t0 = time.time()
        r = screen.post(base + "/completion", body)
        rec = {"id": i, "lib": items[i]["lib"], "domain": items[i].get("domain"), "cond": c, "sample": k,
               "seed": g0.SEED_BASE + k, "content": r["content"], "tokens_predicted": r["tokens_predicted"],
               "tokens_prompt": r.get("tokens_evaluated"), "stop_type": r.get("stop_type"),
               "gen_tok_s": r["timings"]["predicted_per_second"], "wall_s": round(time.time() - t0, 1)}
        with lock:
            with open(gen, "a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"{time.strftime('%H:%M:%S')} {a.arm} {i} {c} s{k} tok={rec['tokens_predicted']} "
                  f"{rec['gen_tok_s']:.1f} tok/s", flush=True)

    with cf.ThreadPoolExecutor(a.workers) as ex:
        for f in [ex.submit(run, j) for j in jobs]:
            f.result()
    print("GENERATE_DONE", flush=True)


def cmd_score(a):
    items, _ = load_items()
    d = os.path.join(RUNS, a.arm)
    gen, sc = os.path.join(d, "gen.jsonl"), os.path.join(d, "score.jsonl")
    done = {(r["id"], r["cond"], r["sample"]) for r in g0.jl(sc)}
    todo = [r for r in g0.jl(gen) if (r["id"], r["cond"], r["sample"]) not in done]
    msg = sp_options.BUDGET_MESSAGE.strip()

    def one(r):
        t = items[r["id"]]
        _, ans = g0.split(r["content"])
        code = screen.answer_code(r["content"], t.get("fence", "python"))
        res = harness.run(t, code) if code is not None else {"ok": False, "error": "no code", "stage": None}
        return {"id": r["id"], "lib": r["lib"], "domain": r.get("domain"), "cond": r["cond"], "sample": r["sample"],
                "pass": bool(res["ok"]), "error": res.get("error"), "stage": res.get("stage"),
                "tokens": r["tokens_predicted"], "has_answer": ans is not None, "has_code": code is not None,
                "budget_hit": msg in r["content"], "capped": r["stop_type"] == "limit"}

    with cf.ThreadPoolExecutor(a.workers) as ex:
        rows = list(ex.map(one, todo))
    with open(sc, "a", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print(f"{a.arm}: scored {len(rows)} ({sum(r['pass'] for r in rows)} pass)")


def cmd_summary(a):
    import numpy as np
    arms = a.arms.split(",")
    sc = {arm: {(r["id"], r["cond"], r["sample"]): r for r in g0.jl(os.path.join(RUNS, arm, "score.jsonl"))}
          for arm in arms}
    out = {"arms": {}}
    for arm in arms:
        rows = list(sc[arm].values())
        by = {}
        for r in rows:
            by.setdefault((r["cond"], r["lib"]), []).append(r["pass"])
        out["arms"][arm] = {"n": len(rows), "pass": float(np.mean([r["pass"] for r in rows])) if rows else None,
                            "tokens_mean": float(np.mean([r["tokens"] for r in rows])) if rows else None,
                            "by_lib": {f"{c}/{l}": float(np.mean(v)) for (c, l), v in sorted(by.items())}}
    if len(arms) >= 2:
        b, t = arms[0], arms[1]
        keys = sorted(set(sc[b]) & set(sc[t]))
        items = sorted({k[0] for k in keys})
        d = np.array([np.mean([sc[t][k]["pass"] - sc[b][k]["pass"] for k in keys if k[0] == i]) for i in items])
        if not keys:
            # arms run in different conditions (e.g. base in A with 3 samples, base_docs in B with 1): pair the
            # per-item mean pass of each arm over its own samples
            def item_means(arm):
                m = {}
                for (i, _, _), r in sc[arm].items():
                    m.setdefault(i, []).append(r["pass"])
                return {i: float(np.mean(v)) for i, v in m.items()}
            mb, mt = item_means(b), item_means(t)
            items = sorted(set(mb) & set(mt))
            d = np.array([mt[i] - mb[i] for i in items])
        rng = np.random.default_rng(20261203)
        bs = rng.integers(0, len(d), size=(10000, len(d)))
        means = d[bs].mean(1)
        out["paired"] = {"pair": f"{t} - {b}", "items": len(items), "diff": float(d.mean()),
                         "ci95": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
                         "wins": int((d > 0).sum()), "losses": int((d < 0).sum())}
    print(json.dumps(out, indent=1))
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


def main():
    p = argparse.ArgumentParser()
    s = p.add_subparsers(dest="cmd", required=True)
    s.add_parser("items")
    g = s.add_parser("generate"); g.add_argument("--arm", required=True); g.add_argument("--port", type=int, default=8087)
    g.add_argument("--conds", default="A"); g.add_argument("--samples", default="0"); g.add_argument("--workers", type=int, default=3)
    g.add_argument("--limit", type=int, default=0, help="smoke tests only")
    g.add_argument("--ids", default="", help="comma-separated item ids only (look-see runs, not a prereg'd result)")
    c = s.add_parser("score"); c.add_argument("--arm", required=True); c.add_argument("--workers", type=int, default=4)
    m = s.add_parser("summary"); m.add_argument("--arms", default="base,table"); m.add_argument("--out")
    a = p.parse_args()
    {"items": cmd_items, "generate": cmd_generate, "score": cmd_score, "summary": cmd_summary}[a.cmd](a)


if __name__ == "__main__":
    main()
