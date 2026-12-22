"""API pilot (prereg/phase2_api_pilot.md): does DeepSeek-V4.1-Flash, given the same docs pack and prompt as our
local model, write clearly better answers on the screen items? No GPU: the local side is the part-2 screen's
condition B (runs/screen/score.jsonl, sample 0).

The key is read from the environment variable OPENROUTER_API_KEY; it is never printed or written anywhere.

usage (run from the repository root):
  api_pilot.py check                         key limit and usage, the model's endpoints and prices
                                             -> results/phase2_api_pilot/endpoints.json (no key in it)
  api_pilot.py generate --samples 0 [--workers 8]
                                             API answers -> runs/api_pilot/gen.jsonl (local; resumable; stops at
                                             the spending cap)
  api_pilot.py score [--workers 4]           -> runs/api_pilot/score.jsonl (local)
  api_pilot.py analyze                       paired comparison with the local model and the prereg's decision
                                             -> results/phase2_api_pilot/summary.json
  api_pilot.py review [--n 20]               side-by-side file for the manual reading -> runs/api_pilot/review.md
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import g0  # noqa: E402
import harness  # noqa: E402
import screen  # noqa: E402

API = "https://openrouter.ai/api/v1"
MODEL = "deepseek/deepseek-v4.1-flash"
RES = "results/phase2_api_pilot"
RUNS = "runs/api_pilot"
GEN = f"{RUNS}/gen.jsonl"
SCORE = f"{RUNS}/score.jsonl"
LOCAL_SCORE = "runs/screen/score.jsonl"
LAB_LIBS = set()   # five screen items were never sent to the API; they are not released, so nothing is left to skip
CAP_USD = 2.50                                     # the key holds 3 USD; stop before it
SAMPLE1_IF_BELOW = 1.20                            # sample 1 only if sample 0 cost at most this (results-independent)
MAX_TOKENS = 16384                                 # as the local model's cap
# Amendment 1 (prereg): pinned to DeepInfra (fp8), no fallback to other providers
PROVIDER = {"only": ["deepinfra"], "allow_fallbacks": False, "sort": "price",
            "max_price": {"prompt": 0.15, "completion": 0.45}, "enforce_distillable_text": True}
WAFER_GEN, WAFER_SCORE = f"{RUNS}/gen_wafer.jsonl", f"{RUNS}/score_wafer.jsonl"   # the 85 stopped answers (side check)
SEED_BASE = 9000
LINE = 0.10                                        # "clearly better": API - local >= 10 points and interval above 0


def key():
    k = os.environ.get("OPENROUTER_API_KEY")
    if not k:
        sys.exit("no key: set OPENROUTER_API_KEY")
    return k


def req(method, path, body=None, timeout=900):
    r = urllib.request.Request(API + path, method=method, data=json.dumps(body).encode() if body is not None else None,
                               headers={"Authorization": "Bearer " + key(), "Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=timeout).read())


def items_sent():
    items, ids = screen.load_items()
    return items, [i for i in ids if items[i]["lib"] not in LAB_LIBS]


def spent():
    return sum((r.get("usage") or {}).get("cost") or 0.0 for r in g0.jl(GEN))


def cmd_check(a):
    k = req("GET", "/key")["data"]
    ep = req("GET", f"/models/{MODEL}/endpoints")["data"]
    eps = [{"provider": e.get("provider_name"), "tag": e.get("tag"), "pricing": e.get("pricing"),
            "quantization": e.get("quantization"), "max_completion_tokens": e.get("max_completion_tokens"),
            "supported_parameters": e.get("supported_parameters")} for e in ep.get("endpoints", [])]
    out = {"model": MODEL, "key_limit": k.get("limit"), "key_usage": k.get("usage"),
           "key_limit_remaining": k.get("limit_remaining"), "n_endpoints": len(eps), "endpoints": eps,
           "checked": time.strftime("%Y-%m-%d %H:%M:%S")}
    os.makedirs(RES, exist_ok=True)
    json.dump(out, open(f"{RES}/endpoints.json", "w"), indent=1)
    print(json.dumps({k2: out[k2] for k2 in ("key_limit", "key_usage", "key_limit_remaining", "n_endpoints")}))
    for e in eps:
        pr = e["pricing"] or {}
        print(f"  {e['provider']:<24} in {float(pr.get('prompt', 0)) * 1e6:.3f}  out {float(pr.get('completion', 0)) * 1e6:.3f} "
              f"USD/M  {e['quantization']}")


def cmd_generate(a):
    items, ids = items_sent()
    os.makedirs(RUNS, exist_ok=True)
    done = {(r["id"], r["sample"]) for r in g0.jl(GEN) if r.get("ok")}
    order = ids[:]
    random.Random(7).shuffle(order)
    samples = list(map(int, a.samples.split(",")))
    if 1 in samples:
        s0 = sum((r.get("usage") or {}).get("cost") or 0.0 for r in g0.jl(GEN) if r["sample"] == 0)
        if s0 > SAMPLE1_IF_BELOW:
            sys.exit(f"sample 1 not run: sample 0 cost {s0:.3f} USD > {SAMPLE1_IF_BELOW} (prereg)")
    jobs = [(i, k) for k in samples for i in order if (i, k) not in done]
    lock = threading.Lock()
    state = {"spent": spent(), "stop": False}
    print(f"{len(jobs)} jobs, spent so far {state['spent']:.4f} USD", flush=True)

    def run(job):
        i, k = job
        if state["stop"]:
            return
        body = {"model": MODEL, "messages": [{"role": "user", "content": screen.prompt_text(items, i, "B")}],
                "max_tokens": MAX_TOKENS, "temperature": 1.0, "top_p": 1.0, "seed": SEED_BASE + k,
                "reasoning": {"effort": "high"}, "usage": {"include": True}, "provider": PROVIDER}
        rec = {"id": i, "domain": items[i]["domain"], "lib": items[i]["lib"], "sample": k}
        t0 = time.time()
        for attempt in range(4):
            try:
                r = req("POST", "/chat/completions", body)
                if "error" in r:
                    raise RuntimeError(json.dumps(r["error"])[:300])
                m = r["choices"][0]["message"]
                rec.update(ok=True, content=m.get("content") or "", reasoning=m.get("reasoning") or "",
                           finish=r["choices"][0].get("finish_reason"), provider=r.get("provider"),
                           usage=r.get("usage"), wall_s=round(time.time() - t0, 1))
                break
            except (urllib.error.HTTPError, urllib.error.URLError, RuntimeError, TimeoutError, KeyError) as e:
                msg = e.read().decode()[:300] if isinstance(e, urllib.error.HTTPError) else str(e)[:300]
                rec.update(ok=False, error=msg)
                time.sleep(5 * (attempt + 1))
        with lock:
            with open(GEN, "a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            state["spent"] += ((rec.get("usage") or {}).get("cost") or 0.0)
            if state["spent"] >= CAP_USD:
                state["stop"] = True
            u = rec.get("usage") or {}
            print(f"{time.strftime('%H:%M:%S')} {i} s{k} ok={rec['ok']} out={u.get('completion_tokens')} "
                  f"cost={u.get('cost')} total={state['spent']:.4f} {rec.get('provider')} {rec.get('error', '')[:120]}",
                  flush=True)

    with cf.ThreadPoolExecutor(a.workers) as ex:
        for f in [ex.submit(run, j) for j in jobs]:
            f.result()
    print("STOPPED_AT_CAP" if state["stop"] else "GENERATE_DONE", f"spent {state['spent']:.4f} USD", flush=True)


def as_content(r):
    """The API answer in the local model's raw format, so that screen.answer_code applies unchanged (code inside the
    reasoning never counts)."""
    return "<|content_thinking|>" + (r.get("reasoning") or "") + "<|end_message|><|content_text|>" + (r.get("content") or "") + "<|end_message|>"


def cmd_score(a):
    items, _ = screen.load_items()
    gen, score = (WAFER_GEN, WAFER_SCORE) if a.wafer else (GEN, SCORE)
    done = {(r["id"], r["sample"]) for r in g0.jl(score)}
    todo = [r for r in g0.jl(gen) if r.get("ok") and (r["id"], r["sample"]) not in done]

    def one(r):
        t = items[r["id"]]
        code = screen.answer_code(as_content(r), t.get("fence", "python"))
        res = harness.run(t, code) if code is not None else {"ok": False, "error": "no code", "stage": None}
        u = r.get("usage") or {}
        return {"id": r["id"], "domain": r["domain"], "lib": r["lib"], "sample": r["sample"], "pass": bool(res["ok"]),
                "error": res.get("error"), "has_code": code is not None, "finish": r.get("finish"),
                "tokens": u.get("completion_tokens"),
                "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                "prompt_tokens": u.get("prompt_tokens"), "cost": u.get("cost"), "provider": r.get("provider")}

    with cf.ThreadPoolExecutor(a.workers) as ex:
        rows = list(ex.map(one, todo))
    with open(score, "a", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print(f"scored {len(rows)} new answers ({sum(r['pass'] for r in rows)} pass)")


def cmd_analyze(a):
    items, ids = items_sent()
    api = {}
    for r in g0.jl(SCORE):
        api.setdefault(r["id"], []).append(r)
    loc = {r["id"]: r for r in g0.jl(LOCAL_SCORE) if r["cond"] == "B" and r["sample"] == 0}
    samples = sorted({r["sample"] for v in api.values() for r in v})
    full = [k for k in samples if all(any(r["sample"] == k for r in api.get(i, [])) for i in ids)]
    missing = [i for i in ids if not any(r["sample"] in full for r in api.get(i, []))]
    use = [i for i in ids if i not in missing]
    pa = {i: sum(r["pass"] for r in api[i] if r["sample"] in full) / max(1, len(full)) for i in use}
    pl = {i: float(loc[i]["pass"]) for i in use}

    def block(sel):
        dl = {}
        for i in sel:
            dl.setdefault(items[i]["domain"], []).append(pa[i] - pl[i])
        rr = [r for i in sel for r in api[i] if r["sample"] in full]
        return {"n_items": len(sel), "pass1_api": sum(pa[i] for i in sel) / len(sel),
                "pass1_local": sum(pl[i] for i in sel) / len(sel),
                "api-local": sum(sum(v) for v in dl.values()) / len(sel), "api-local_ci95": g0.boot(dl),
                "api>local_items": sum(pa[i] > pl[i] for i in sel), "local>api_items": sum(pl[i] > pa[i] for i in sel),
                "local_fail_api_pass_items": sum(pl[i] == 0 and pa[i] > 0 for i in sel),
                "local_fail_items": sum(pl[i] == 0 for i in sel),
                "api_tokens_mean": sum(r["tokens"] or 0 for r in rr) / max(1, len(rr)),
                "api_reasoning_tokens_mean": sum(r["reasoning_tokens"] or 0 for r in rr) / max(1, len(rr)),
                "local_tokens_mean": sum(loc[i]["tokens"] for i in sel) / len(sel),
                "api_no_code": sum(not r["has_code"] for r in rr),
                "api_truncated": sum(r["finish"] == "length" for r in rr)}

    out = {"model": MODEL, "samples_used": full, "n_items": len(use), "missing_items": missing,
           "cost_usd": sum(r["cost"] or 0 for v in api.values() for r in v),
           "providers": sorted({json.dumps(r["provider"]) for v in api.values() for r in v}),
           "pooled": block(use),
           "by_domain": {d: block([i for i in use if items[i]["domain"] == d]) for d in screen.DOMAINS}}
    # side check (Amendment 1, not part of the decision): the 85 answers from Wafer (mxfp4) on the same items
    wf = {r["id"]: r for r in g0.jl(WAFER_SCORE) if r["sample"] == 0}
    di = {r["id"]: r for v in api.values() for r in v if r["sample"] == 0}
    common = [i for i in use if i in wf and i in di]
    if common:
        out["side_wafer_vs_deepinfra"] = {
            "n_items": len(common), "pass1_wafer": sum(wf[i]["pass"] for i in common) / len(common),
            "pass1_deepinfra": sum(di[i]["pass"] for i in common) / len(common),
            "pass1_local": sum(pl[i] for i in common) / len(common),
            "wafer_tokens_mean": sum(wf[i]["tokens"] or 0 for i in common) / len(common),
            "deepinfra_tokens_mean": sum(di[i]["tokens"] or 0 for i in common) / len(common),
            "wafer_cost": sum(wf[i]["cost"] or 0 for i in common),
            "deepinfra_cost": sum(di[i]["cost"] or 0 for i in common)}
    p = out["pooled"]
    clear = p["api-local"] >= LINE and p["api-local_ci95"][0] > 0
    out["decision_rule"] = (f"clearly better if API - local >= {LINE:.2f} pooled and its 95 % interval lies above 0; "
                            "otherwise not clearly better")
    out["decision"] = "API CLEARLY BETTER" if clear else "NOT CLEARLY BETTER"
    os.makedirs(RES, exist_ok=True)
    json.dump(out, open(f"{RES}/summary.json", "w"), indent=1)
    print(out["decision"], json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in p.items()}))
    for d in screen.DOMAINS:
        b = out["by_domain"][d]
        print(f"  {d:<10} api {b['pass1_api']:.2f} local {b['pass1_local']:.2f} diff {b['api-local']:+.2f}")
    print(f"cost {out['cost_usd']:.4f} USD")


def cmd_review(a):
    """Pairs for the manual reading: every item where the two disagree, plus a fixed random draw of items both pass."""
    items, ids = items_sent()
    api = {r["id"]: r for r in g0.jl(GEN) if r.get("ok") and r["sample"] == 0}
    sa = {r["id"]: r for r in g0.jl(SCORE) if r["sample"] == 0}
    lg = {r["id"]: r for r in g0.jl("runs/screen/gen.jsonl") if r["cond"] == "B" and r["sample"] == 0}
    ls = {r["id"]: r for r in g0.jl(LOCAL_SCORE) if r["cond"] == "B" and r["sample"] == 0}
    both = [i for i in ids if i in sa and sa[i]["pass"] and ls[i]["pass"]]
    diff = [i for i in ids if i in sa and sa[i]["pass"] != ls[i]["pass"]]
    pick = diff + sorted(random.Random(5).sample(both, min(a.n, len(both))))
    with open(f"{RUNS}/review.md", "w", encoding="utf-8") as f:
        for i in pick:
            _, lans = g0.split(lg[i]["content"])
            f.write(f"# {i}  (api pass={sa[i]['pass']}, local pass={ls[i]['pass']})\n\n## Task\n{items[i]['prompt']}\n\n"
                    f"## Local answer ({ls[i]['tokens']} tokens)\n{lans}\n\n## API answer ({sa[i]['tokens']} tokens)\n"
                    f"{api[i]['content']}\n\n---\n\n")
    print(f"{len(pick)} pairs ({len(diff)} disagreements) -> {RUNS}/review.md")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("check")
    s = sp.add_parser("generate"); s.add_argument("--samples", default="0"); s.add_argument("--workers", type=int, default=8)
    s = sp.add_parser("score"); s.add_argument("--workers", type=int, default=4)
    s.add_argument("--wafer", action="store_true", help="score the stopped Wafer answers (Amendment 1 side check)")
    sp.add_parser("analyze")
    s = sp.add_parser("review"); s.add_argument("--n", type=int, default=20)
    a = ap.parse_args()
    {"check": cmd_check, "generate": cmd_generate, "score": cmd_score, "analyze": cmd_analyze,
     "review": cmd_review}[a.cmd](a)
