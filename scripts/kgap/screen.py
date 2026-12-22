"""Screen (prereg/phase2_screen.md): per-domain knowledge-gap screen on the phase-1 model as served, plus two
engine checks for part 4 (total throughput with more, smaller slots; what llama-server's n_probs returns).

Items: the 196 screen items of results/phase2_p1/screen_manifest.json (six domains; tuning items only).
Conditions per item (paired: same item, same seed), rendered exactly as in G0 (scripts/kgap/g0.py):
  A  the task prompt alone
  B  the task's docs pack, then the task prompt (G0's wrapper)

usage (run from the repository root):
  screen.py sanity [--workers 4]       CPU checks of the scoring path (no model; Docker containers must be up)
                                       -> results/phase2_screen/sanity.json
  screen.py render --port P            render the item with the longest docs pack (A and B), check the budget path
  screen.py nprobs --port P            what n_probs = 32 returns (pre-sampling softmax, coverage, speed cost)
  screen.py slots --port P --np N      total generation throughput of the running server with N slots
  screen.py generate --port P --samples 0[,1] [--workers N]
                                       raw /completion generations -> runs/screen/gen.jsonl (local; resumable)
  screen.py score [--workers 4]        score every generation not yet scored -> runs/screen/score.jsonl (local)
  screen.py analyze                    per-domain metrics, bootstrap intervals, proposed data weights
                                       -> results/phase2_screen/summary.json
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import os
import random
import re
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import g0  # noqa: E402  (prompt wrapper, settings, output split, bootstrap: identical to G0)
import harness  # noqa: E402
import sp_options  # noqa: E402

DOMAINS = ["languages", "3d", "web", "databases", "security", "data"]
MANIFEST = "results/phase2_p1/screen_manifest.json"
RES = "results/phase2_screen"
RUNS = "runs/screen"
GEN = f"{RUNS}/gen.jsonl"
SCORE = f"{RUNS}/score.jsonl"
CONDS = ["A", "B"]
SLOT_CTX_MIN = 24576          # every prompt + N_PREDICT must fit a slot of this size (np 3 or 4 at -c 98304)
FLOOR_SHARE = 0.5             # weight rule: half of the domain data split evenly, half by the measured gap
NPROBS = 32


# ---------------------------------------------------------------- items, prompts, answers
def load_items():
    man = json.load(open(MANIFEST))
    items = {}
    for path in man["files"]:
        for t in harness.load(path):
            items[t["id"]] = t
    ids = sorted(man["items"])
    assert set(ids) == set(items), "manifest and item files disagree"
    return items, ids


def prompt_text(items, i, cond):
    t = items[i]
    return t["prompt"] if cond == "A" else g0.WRAP.format(docs=t["docs"], prompt=t["prompt"])


BLOCK = re.compile(r"```[\w+#.-]*[ \t]*\n.*?```", re.S)


def answer_code(content, fence):
    """The code that is run, from the visible answer only (code inside the thinking never counts); None if there is
    no visible answer or no code block. Python: G0's rule (last ```python / ```py / bare block). Other fences:
    harness.extract_code (last block tagged with the fence or an alias, else the last block of any tag)."""
    _, ans = g0.split(content)
    if ans is None:
        return None
    if fence == "python":
        blocks = re.findall(r"```(?:python|py|Python)?[ \t]*\n(.*?)```", ans, re.S)
        return blocks[-1] if blocks else None
    if not BLOCK.search(ans):
        return None
    return harness.extract_code(ans, fence)


def jl(path):
    return g0.jl(path)


def post(url, body, timeout=7200):
    return g0.post(url, body, timeout)


def save(name, obj):
    os.makedirs(RES, exist_ok=True)
    json.dump(obj, open(f"{RES}/{name}", "w"), indent=1)


# ---------------------------------------------------------------- CPU sanity of the scoring path
def cmd_sanity(a):
    """Known answers must get the right verdict, in every runtime:
    right     the reference in a well-formed answer (thinking + visible answer, ```<fence>)      -> must pass
    alias     the same with the fence's first alias tag (```js, ```ts, ```py, ...), where one exists -> must pass
    old       the task's old-API answer in a well-formed answer, where one exists               -> must fail
    thinking  the reference only inside the thinking, no visible answer (capped run)            -> must fail
    noblock   a visible answer with prose and no code block                                     -> must fail"""
    items, ids = load_items()

    def wrap(think, ans):
        s = "<|content_thinking|>" + think
        if ans is not None:
            s += "<|end_message|><|content_text|>" + ans + "<|end_message|>"
        return s

    cases = []
    for i in ids:
        t = items[i]
        f = t.get("fence", "python")
        cases.append((i, "right", True, wrap("Let me think.\n```python\nprint(1)\n```\n", f"Here:\n```{f}\n{t['ref']}\n```\n")))
        al = [x for x in harness.FENCE_ALIASES.get(f, ()) if x != f]
        if al:
            cases.append((i, "alias", True, wrap("ok", f"```{al[0]}\n{t['ref']}\n```")))
        if t.get("old"):
            cases.append((i, "old", False, wrap("ok", f"```{f}\n{t['old']}\n```")))
        cases.append((i, "thinking", False, wrap(f"```{f}\n{t['ref']}\n```\n", None)))
        cases.append((i, "noblock", False, wrap("ok", "Use the new API as described.")))

    def one(c):
        i, kind, want, content = c
        code = answer_code(content, items[i].get("fence", "python"))
        r = harness.run(items[i], code) if code is not None else {"ok": False, "error": "no code"}
        return {"id": i, "domain": items[i]["domain"], "kind": kind, "want": want, "got": bool(r["ok"]),
                "error": r.get("error")}

    with cf.ThreadPoolExecutor(a.workers) as ex:
        rows = list(ex.map(one, cases))
    bad = [r for r in rows if r["got"] != r["want"]]
    summ = {}
    for d in DOMAINS:
        for kind in ("right", "alias", "old", "thinking", "noblock"):
            rr = [r for r in rows if r["domain"] == d and r["kind"] == kind]
            if rr:
                summ[f"{d}/{kind}"] = f"{sum(r['got'] == r['want'] for r in rr)}/{len(rr)}"
    save("sanity.json", {"n_cases": len(rows), "n_wrong_verdict": len(bad), "by_domain_kind": summ, "wrong": bad})
    print(json.dumps(summ, indent=1))
    print(f"{len(rows) - len(bad)}/{len(rows)} verdicts as expected")
    sys.exit(1 if bad else 0)


# ---------------------------------------------------------------- GPU-side checks
def render(base, items, i, cond):
    p = post(base + "/apply-template", {"messages": [{"role": "user", "content": prompt_text(items, i, cond)}]})["prompt"]
    n = len(post(base + "/tokenize", {"content": p, "add_special": False, "parse_special": True})["tokens"])
    return p, n


def cmd_render(a):
    items, ids = load_items()
    base = f"http://127.0.0.1:{a.port}"
    i = max(ids, key=lambda x: len(items[x]["docs"]) + len(items[x]["prompt"]))
    out, ok = {}, True
    for c in CONDS:
        p, n = render(base, items, i, c)
        has_docs = items[i]["docs"][:200] in p
        good = items[i]["prompt"] in p and has_docs == (c == "B") and n + g0.N_PREDICT <= SLOT_CTX_MIN
        ok &= good
        out[c] = {"tokens": n, "has_task_docs": has_docs, "ok": good}
        if c == "A":
            prompt_a = p
    sp = argparse.Namespace(min_p=g0.MIN_P, budget=64, budget_message=sp_options.BUDGET_MESSAGE)
    r = post(base + "/completion", dict(g0.SETTINGS, **sp_options.fields(sp), prompt=prompt_a, seed=1,
                                        n_predict=1500))
    bud = {"message_seen": sp_options.BUDGET_MESSAGE.strip() in r["content"],
           "has_answer": "<|content_text|>" in r["content"], "tokens": r["tokens_predicted"]}
    ok &= bud["message_seen"] and bud["has_answer"]
    save("render_check.json", {"item": i, "ok": ok, "conditions": out, "budget_check": bud})
    print("budget check:", bud)
    print(f"render check on {i}: " + ", ".join(f"{c} {out[c]['tokens']} tok ok={out[c]['ok']}" for c in CONDS))
    sys.exit(0 if ok else 1)


def nprobs_items(items, ids):
    order = ids[:]
    random.Random(13).shuffle(order)
    return order[:3]


def cmd_nprobs(a):
    """What llama-server b12815 returns for n_probs (part 4 saves the teacher's top-32 during generation).
    With post_sampling_probs false the server takes the softmax of the raw logits over the whole vocabulary
    (tools/server/server-common.cpp get_token_probabilities), i.e. before temperature, min_p and the budget sampler.
    Checked here: shape and order of the output; that the first position's probabilities do not depend on min_p; how
    much probability mass the top 32 hold; the rank of the sampled token (also at tokens forced by the budget);
    the speed cost of n_probs = 32; the size of the response."""
    items, ids = load_items()
    base = f"http://127.0.0.1:{a.port}"
    sp = argparse.Namespace(min_p=g0.MIN_P, budget=g0.BUDGET, budget_message=sp_options.BUDGET_MESSAGE)
    prof = sp_options.fields(sp)
    out = {"n_probs": NPROBS, "post_sampling_probs": False, "items": []}
    ok = True
    for i in nprobs_items(items, ids):
        prompt, _ = render(base, items, i, "B")
        body = dict(g0.SETTINGS, **prof, prompt=prompt, seed=4242, n_predict=a.n_predict)
        t0 = time.time()
        plain = post(base + "/completion", body)
        t_plain = time.time() - t0
        t0 = time.time()
        raw = urllib_post_raw(base + "/completion", dict(body, n_probs=NPROBS, post_sampling_probs=False))
        t_probs = time.time() - t0
        withp = json.loads(raw)
        cp = withp.get("completion_probabilities") or []
        n_tok = withp["tokens_predicted"]
        # the server drops the entries of a (partial) stop-string match at the end, so a few may be missing
        shape_ok = len(cp) >= n_tok - 16 and all(len(e.get("top_logprobs", [])) == NPROBS for e in cp)
        sorted_ok = all(all(x["logprob"] >= y["logprob"] - 1e-6 for x, y in zip(e["top_logprobs"], e["top_logprobs"][1:]))
                        for e in cp)
        mass = [sum(math.exp(x["logprob"]) for x in e["top_logprobs"]) for e in cp]
        mass_ok = all(m <= 1.0 + 1e-3 for m in mass)
        ranks = []
        for e in cp:
            tops = [x["id"] for x in e["top_logprobs"]]
            ranks.append(tops.index(e["id"]) if e["id"] in tops else None)
        same_text = plain["content"] == withp["content"]
        # first position under min_p 0 (no budget): the pre-sampling distribution must be the same
        r0 = post(base + "/completion", dict(g0.SETTINGS, prompt=prompt, seed=4242, n_predict=1, min_p=0.0,
                                             n_probs=NPROBS, post_sampling_probs=False))
        first_a = {x["id"]: x["logprob"] for x in cp[0]["top_logprobs"]}
        first_b = {x["id"]: x["logprob"] for x in r0["completion_probabilities"][0]["top_logprobs"]}
        first_diff = max(abs(first_a[k] - first_b.get(k, -99.0)) for k in first_a)
        # a short budget forces the budget message: rank of the forced tokens under the model's own distribution
        rb = post(base + "/completion", dict(body, n_predict=600, n_probs=NPROBS, post_sampling_probs=False,
                                             reasoning_budget_tokens=128))
        forced = budget_forced_ranks(rb)
        row = {"id": i, "tokens": n_tok, "entries": len(cp), "shape_ok": shape_ok, "sorted_ok": sorted_ok,
               "mass_ok": mass_ok, "mass_top32_mean": sum(mass) / len(mass), "mass_top32_min": min(mass),
               "mass_top32_p10": sorted(mass)[len(mass) // 10],
               "sampled_rank0_share": sum(r == 0 for r in ranks) / len(ranks),
               "sampled_outside_top32": sum(r is None for r in ranks),
               "special_entries": sum(e.get("token", "").startswith("<|") for e in cp),
               "same_text_with_and_without_nprobs": same_text,
               "first_pos_max_abs_logprob_diff_minp_0_vs_005": first_diff,
               "tok_s_plain": plain["timings"]["predicted_per_second"],
               "tok_s_nprobs": withp["timings"]["predicted_per_second"],
               "wall_s_plain": round(t_plain, 1), "wall_s_nprobs": round(t_probs, 1),
               "response_bytes_per_token": round(len(raw) / max(n_tok, 1)), "budget_forced": forced}
        ok &= shape_ok and sorted_ok and mass_ok and first_diff < 1e-4
        out["items"].append(row)
        print(json.dumps({k: v for k, v in row.items() if k != "budget_forced"}), flush=True)
    out["ok"] = ok
    save("nprobs_check.json", out)
    sys.exit(0 if ok else 1)


def urllib_post_raw(url, body, timeout=7200):
    import urllib.request
    r = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(r, timeout=timeout).read()


def budget_forced_ranks(r):
    """Ranks (in the pre-sampling top 32) of the tokens that spell the budget message, if it was forced."""
    cp = r.get("completion_probabilities") or []
    text = "".join(e.get("token", "") for e in cp)
    msg = sp_options.BUDGET_MESSAGE.strip()
    k = text.find(msg)
    if k < 0:
        return {"seen": False}
    pos, acc = [], 0
    for n, e in enumerate(cp):
        s, acc = acc, acc + len(e.get("token", ""))
        if acc > k and s < k + len(msg):
            pos.append(n)
    ranks = []
    for n in pos:
        tops = [x["id"] for x in cp[n]["top_logprobs"]]
        ranks.append(tops.index(cp[n]["id"]) if cp[n]["id"] in tops else None)
    return {"seen": True, "n_tokens": len(pos), "ranks": ranks, "outside_top32": sum(x is None for x in ranks)}


def cmd_slots(a):
    """Total generation throughput of the running server with --np slots: two rounds of np concurrent requests, each
    a B prompt of the screen set and exactly n_predict generated tokens (ignore_eos; no reasoning budget, so every
    request has the same length); serving-profile sampling otherwise."""
    items, ids = load_items()
    base = f"http://127.0.0.1:{a.port}"
    order = ids[:]
    random.Random(11).shuffle(order)
    rounds = []
    for rnd in range(2):
        batch = order[rnd * a.np:(rnd + 1) * a.np]
        prompts = [render(base, items, i, "B")[0] for i in batch]

        def one(k):
            body = dict(g0.SETTINGS, prompt=prompts[k], seed=500 + k, n_predict=a.n_predict, ignore_eos=True,
                        min_p=g0.MIN_P)
            r = post(base + "/completion", body)
            return {"tokens": r["tokens_predicted"], "prompt_tokens": r.get("tokens_evaluated"),
                    "tok_s": r["timings"]["predicted_per_second"], "pp_tok_s": r["timings"].get("prompt_per_second")}

        t0 = time.time()
        with cf.ThreadPoolExecutor(a.np) as ex:
            rr = list(ex.map(one, range(len(prompts))))
        wall = time.time() - t0
        tot = sum(r["tokens"] for r in rr)
        rounds.append({"wall_s": round(wall, 1), "tokens": tot, "total_tok_s": tot / wall,
                       "per_stream_tok_s_mean": sum(r["tok_s"] for r in rr) / len(rr), "requests": rr})
        print(f"np={a.np} round {rnd}: {tot} tokens in {wall:.0f} s = {tot / wall:.1f} tok/s total", flush=True)
    path = f"{RES}/slots.json"
    allr = json.load(open(path)) if os.path.exists(path) else {}
    allr[str(a.np)] = {"n_predict": a.n_predict, "slot_ctx": 98304 // a.np, "rounds": rounds,
                       "total_tok_s": sum(r["total_tok_s"] for r in rounds) / len(rounds)}
    save("slots.json", allr)


def cmd_pick_np(a):
    """Prereg rule: the screen runs with np = 4 if its total throughput is at least 5 % above np = 3's, else np = 3
    (only these two give slots that hold the longest prompt plus the 16 384-token cap)."""
    s = json.load(open(f"{RES}/slots.json"))
    print(4 if "4" in s and "3" in s and s["4"]["total_tok_s"] >= 1.05 * s["3"]["total_tok_s"] else 3)


# ---------------------------------------------------------------- generation and scoring
def cmd_generate(a):
    items, ids = load_items()
    base = f"http://127.0.0.1:{a.port}"
    sp = argparse.Namespace(min_p=g0.MIN_P, budget=g0.BUDGET, budget_message=sp_options.BUDGET_MESSAGE)
    extra = sp_options.fields(sp)
    os.makedirs(RUNS, exist_ok=True)
    done = {(r["id"], r["cond"], r["sample"]) for r in jl(GEN)}
    # sample-major; within a sample both conditions of an item run next to each other, items in a fixed shuffled
    # order, so that conditions see the same server state and domains are spread over the run
    order = ids[:]
    random.Random(7).shuffle(order)
    jobs = [(i, c, k) for k in map(int, a.samples.split(",")) for i in order for c in CONDS if (i, c, k) not in done]
    lock = threading.Lock()
    print(f"{len(jobs)} jobs", flush=True)

    def run(job):
        i, c, k = job
        prompt = post(base + "/apply-template",
                      {"messages": [{"role": "user", "content": prompt_text(items, i, c)}]})["prompt"]
        body = dict(g0.SETTINGS, **extra, prompt=prompt, seed=g0.SEED_BASE + k)
        t0 = time.time()
        r = post(base + "/completion", body)
        rec = {"id": i, "domain": items[i]["domain"], "lib": items[i]["lib"], "cond": c, "sample": k,
               "seed": g0.SEED_BASE + k, "content": r["content"], "tokens_predicted": r["tokens_predicted"],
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
        t = items[r["id"]]
        _, ans = g0.split(r["content"])
        code = answer_code(r["content"], t.get("fence", "python"))
        res = harness.run(t, code) if code is not None else {"ok": False, "error": "no code", "stage": None}
        return {"id": r["id"], "domain": r["domain"], "lib": r["lib"], "cond": r["cond"], "sample": r["sample"],
                "pass": bool(res["ok"]), "error": res.get("error"), "stage": res.get("stage"),
                "tokens": r["tokens_predicted"], "tokens_prompt": r["tokens_prompt"], "has_answer": ans is not None,
                "has_code": code is not None, "budget_hit": msg in r["content"], "capped": r["stop_type"] == "limit"}

    with cf.ThreadPoolExecutor(a.workers) as ex:
        rows = list(ex.map(one, todo))
    with open(SCORE, "a", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print(f"scored {len(rows)} new generations ({sum(r['pass'] for r in rows)} pass)")


def error_class(e):
    if not e:
        return "check false"
    m = re.match(r"([A-Za-z_][\w.]*(Error|Exception|Exit))", e)
    if m:
        return m.group(1).split(".")[-1]
    return "no verdict" if e.startswith(("no result line", "timeout")) else "other"


def weights(gaps):
    """Prereg rule: w_d = FLOOR_SHARE / 6 + (1 - FLOOR_SHARE) * max(gap_d, 0) / sum_e max(gap_e, 0); uniform if no
    domain has a positive gap. These are shares of the domain part of the teacher data (the general-coding guard
    data is set apart)."""
    pos = {d: max(g, 0.0) for d, g in gaps.items()}
    tot = sum(pos.values())
    n = len(gaps)
    if tot <= 0:
        return {d: 1.0 / n for d in gaps}
    return {d: FLOOR_SHARE / n + (1 - FLOOR_SHARE) * pos[d] / tot for d in gaps}


def cmd_analyze(a):
    items, ids = load_items()
    rows = jl(SCORE)
    by = {}
    for r in rows:
        by.setdefault((r["id"], r["cond"]), []).append(r)
    samples = sorted({r["sample"] for r in rows})
    # only samples complete for every item and both conditions are used (an unfinished sample is reported, not used)
    full = [k for k in samples if all(any(r["sample"] == k for r in by.get((i, c), [])) for i in ids for c in CONDS)]
    rows = [r for r in rows if r["sample"] in full]
    by = {}
    for r in rows:
        by.setdefault((r["id"], r["cond"]), []).append(r)
    bad = [(i, c) for i in ids for c in CONDS if sorted(r["sample"] for r in by[(i, c)]) != full]
    assert not bad, f"duplicated samples: {bad[:5]}"
    p = {(i, c): sum(r["pass"] for r in by[(i, c)]) / len(by[(i, c)]) for i in ids for c in CONDS}
    out = {"samples_used": full, "samples_seen": samples, "n_items": len(ids), "n_generations": len(rows)}

    def block(sel, strata):
        d = {"n_items": len(sel)}
        for c in CONDS:
            d[f"pass1_{c}"] = sum(p[(i, c)] for i in sel) / len(sel)
            rr = [r for i in sel for r in by[(i, c)]]
            d[f"tokens_mean_{c}"] = sum(r["tokens"] for r in rr) / len(rr)
            d[f"budget_hit_{c}"] = sum(r["budget_hit"] for r in rr)
            d[f"capped_{c}"] = sum(r["capped"] for r in rr)
            d[f"no_code_{c}"] = sum(not r["has_code"] for r in rr)
            d[f"no_verdict_{c}"] = sum(str(r.get("error") or "").startswith(("no result line", "timeout")) for r in rr)
            errs = {}
            for r in rr:
                if not r["pass"]:
                    k = "no code" if not r["has_code"] else error_class(r.get("error"))
                    errs[k] = errs.get(k, 0) + 1
            d[f"fail_classes_{c}"] = dict(sorted(errs.items(), key=lambda x: -x[1]))
        dl = {}
        for i in sel:
            dl.setdefault(strata(i), []).append(p[(i, "B")] - p[(i, "A")])
        d["B-A"] = sum(sum(v) for v in dl.values()) / len(sel)
        d["B-A_ci95"] = g0.boot(dl)
        d["B>A_items"] = sum(p[(i, "B")] > p[(i, "A")] for i in sel)
        d["A>B_items"] = sum(p[(i, "A")] > p[(i, "B")] for i in sel)
        d["A_fail_items"] = sum(p[(i, "A")] == 0 for i in sel)
        d["A0_B_pos_items"] = sum(p[(i, "A")] == 0 and p[(i, "B")] > 0 for i in sel)
        d["B0_items"] = sum(p[(i, "B")] == 0 for i in sel)
        return d

    out["pooled"] = block(ids, lambda i: items[i]["domain"])
    out["by_domain"] = {d: block([i for i in ids if items[i]["domain"] == d], lambda i: "all") for d in DOMAINS}
    subs = {}
    for i in ids:
        subs.setdefault((items[i]["domain"], items[i]["lib"]), []).append(i)
    out["by_subarea"] = {}
    for (d, lib), sel in sorted(subs.items()):
        n = len(sel)
        win = sum(p[(i, "A")] == 0 and p[(i, "B")] > 0 for i in sel)
        out["by_subarea"][f"{d}/{lib}"] = {
            "n_items": n, "pass1_A": sum(p[(i, "A")] for i in sel) / n, "pass1_B": sum(p[(i, "B")] for i in sel) / n,
            "B-A": sum(p[(i, "B")] - p[(i, "A")] for i in sel) / n, "A0_B_pos_items": win,
            "B0_items": sum(p[(i, "B")] == 0 for i in sel),
            # advisory only (prereg): a smoothed share of items with a docs-fixable gap, for the part-4 mix inside a
            # domain
            "gap_rate_smoothed": (win + 1) / (n + 2)}
    gaps = {d: out["by_domain"][d]["B-A"] for d in DOMAINS}
    out["weight_rule"] = (f"w_d = {FLOOR_SHARE}/6 + {1 - FLOOR_SHARE} * max(B-A_d, 0) / sum max(B-A, 0); shares of the "
                          "domain part of the teacher data")
    out["weights_proposed"] = weights(gaps)
    out["weights_d44_start"] = {"languages": 0.22, "3d": 0.18, "web": 0.18, "databases": 0.14, "security": 0.14,
                                "data": 0.14}
    # flags fixed in the prereg: where the docs teacher is weak (needs hints or verified solutions in part 4)
    out["flags"] = {d: [f for f, cond in (("docs teacher weak: B pass@1 < 0.5", out["by_domain"][d]["pass1_B"] < 0.5),
                                         ("small gap: B-A interval includes 0", out["by_domain"][d]["B-A_ci95"][0] <= 0),
                                         ("harness: no-verdict runs > 5 %",
                                          (out["by_domain"][d]["no_verdict_A"] + out["by_domain"][d]["no_verdict_B"])
                                          > 0.05 * 2 * out["by_domain"][d]["n_items"] * len(full)))
                         if cond] for d in DOMAINS}
    save("summary.json", out)
    print(json.dumps({d: {"A": round(out["by_domain"][d]["pass1_A"], 3), "B": round(out["by_domain"][d]["pass1_B"], 3),
                          "B-A": round(gaps[d], 3), "ci": [round(x, 3) for x in out["by_domain"][d]["B-A_ci95"]],
                          "w": round(out["weights_proposed"][d], 3)} for d in DOMAINS}, indent=1))
    print("pooled B-A", round(out["pooled"]["B-A"], 3), [round(x, 3) for x in out["pooled"]["B-A_ci95"]])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("sanity"); s.add_argument("--workers", type=int, default=4)
    s = sp.add_parser("render"); s.add_argument("--port", type=int, default=8087)
    s = sp.add_parser("nprobs"); s.add_argument("--port", type=int, default=8087)
    s.add_argument("--n-predict", type=int, default=2048)
    s = sp.add_parser("slots"); s.add_argument("--port", type=int, default=8087); s.add_argument("--np", type=int, required=True)
    s.add_argument("--n-predict", type=int, default=1536)
    sp.add_parser("pick-np")
    s = sp.add_parser("generate"); s.add_argument("--port", type=int, default=8087)
    s.add_argument("--samples", default="0"); s.add_argument("--workers", type=int, default=3)
    s = sp.add_parser("score"); s.add_argument("--workers", type=int, default=4)
    sp.add_parser("analyze")
    a = ap.parse_args()
    {"sanity": cmd_sanity, "render": cmd_render, "nprobs": cmd_nprobs, "slots": cmd_slots, "pick-np": cmd_pick_np,
     "generate": cmd_generate, "score": cmd_score, "analyze": cmd_analyze}[a.cmd](a)
