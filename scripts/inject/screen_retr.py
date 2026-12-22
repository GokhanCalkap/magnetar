"""Screen run with retrieved docs (prereg/inject_retriever_v0.md): condition R on the 196 screen items, compared with
the saved condition A (no docs) and B (oracle docs pack) answers of the 2026-11-30 screen (runs/screen, sample 0).

Everything except the docs text is the screen's: scripts/kgap/screen.py's generation and scoring code (imported and
pointed at another folder), its server (scripts/mt_server.sh, llama.cpp b12815, three slots), settings, seed 9000
(sample 0), answer extraction and harness. Condition R = G0's wrapper around the retrieved context
(results/inject_retr_v0/contexts.jsonl, built by scripts/inject/retriever.py before the run and committed); an item
whose retrieval is empty gets the prompt alone (as in A).

usage (repository root):
  screen_retr.py generate --port 8087 [--workers 3]   -> runs/screen_retr/gen.jsonl (resumable)
  screen_retr.py score [--workers 4]                  -> runs/screen_retr/score.jsonl (Docker containers up)
  screen_retr.py analyze                              -> results/inject_retr_v0/summary.json
"""
import argparse
import json
import os
import sys
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "kgap"))
sys.path.insert(0, os.path.join(HERE, ".."))
import g0  # noqa: E402
import screen  # noqa: E402

CTX = "runs/screen_retr/contexts.jsonl"
RES = "results/inject_retr_v0"
SCREEN_SCORE = "runs/screen/score.jsonl"
screen.RUNS = "runs/screen_retr"
screen.GEN = f"{screen.RUNS}/gen.jsonl"
screen.SCORE = f"{screen.RUNS}/score.jsonl"
screen.CONDS = ["R"]

_ctx = {}
_ctx_lock = threading.Lock()


def contexts():
    # loaded once under a lock: the generate workers call this from three threads at once, and without the lock a
    # thread could read the dict while another was still filling it (KeyError, run of 2026-12-03)
    with _ctx_lock:
        if not _ctx:
            d = {}
            for line in open(CTX, encoding="utf-8"):
                r = json.loads(line)
                d[r["id"]] = r
            _ctx.update(d)
    return _ctx


_orig_prompt_text = screen.prompt_text


def prompt_text(items, i, cond):
    if cond != "R":
        return _orig_prompt_text(items, i, cond)
    c = contexts()[i]["context"]
    return g0.WRAP.format(docs=c, prompt=items[i]["prompt"]) if c else items[i]["prompt"]


screen.prompt_text = prompt_text


def cmd_analyze(a):
    items, ids = screen.load_items()
    ctx = contexts()
    p = {}
    for path, conds in ((SCREEN_SCORE, ("A", "B")), (screen.SCORE, ("R",))):
        for r in g0.jl(path):
            if r["sample"] == 0 and r["cond"] in conds:
                assert (r["id"], r["cond"]) not in p, ("duplicate", r["id"], r["cond"])
                p[(r["id"], r["cond"])] = float(r["pass"])
    missing = [(i, c) for i in ids for c in "ABR" if (i, c) not in p]
    covered_tags = {c["tag"] for c in _store_docs_tags()}

    def block(sel):
        d = {"n_items": len(sel)}
        for c in "ABR":
            d[f"pass1_{c}"] = sum(p[(i, c)] for i in sel) / len(sel)
        for x, y in (("R", "A"), ("B", "A"), ("R", "B")):
            dl = {}
            for i in sel:
                dl.setdefault(items[i]["domain"], []).append(p[(i, x)] - p[(i, y)])
            d[f"{x}-{y}"] = sum(sum(v) for v in dl.values()) / len(sel)
            d[f"{x}-{y}_ci95"] = g0.boot(dl)
        # rule quantity: R - A - 0.5 (B - A) = R - (A + B) / 2; >= 0 means at least half of the oracle gain kept
        dl = {}
        for i in sel:
            dl.setdefault(items[i]["domain"], []).append(p[(i, "R")] - 0.5 * p[(i, "A")] - 0.5 * p[(i, "B")])
        d["half_gain_margin"] = sum(sum(v) for v in dl.values()) / len(sel)
        d["half_gain_margin_ci95"] = g0.boot(dl)
        d["kept_fraction"] = (d["R-A"] / d["B-A"]) if d["B-A"] else None
        d["R>A_items"] = sum(p[(i, "R")] > p[(i, "A")] for i in sel)
        d["A>R_items"] = sum(p[(i, "A")] > p[(i, "R")] for i in sel)
        return d

    if missing:
        print(f"missing {len(missing)} (item, cond) pairs, e.g. {missing[:5]}")
        return 1
    out = {"all": block(ids),
           "covered": block([i for i in ids if items[i]["lib"] in covered_tags]),
           "uncovered": block([i for i in ids if items[i]["lib"] not in covered_tags]),
           "by_domain": {dm: block([i for i in ids if items[i]["domain"] == dm]) for dm in screen.DOMAINS},
           "empty_retrieval": sum(not ctx[i]["context"] for i in ids),
           "covered_libs": sorted(covered_tags)}
    rows = g0.jl(screen.SCORE)
    out["R_tokens_mean"] = sum(r["tokens"] for r in rows) / len(rows)
    out["R_prompt_tokens_mean"] = sum(r["tokens_prompt"] or 0 for r in rows) / len(rows)
    out["R_capped"] = sum(r["capped"] for r in rows)
    out["R_budget_hit"] = sum(r["budget_hit"] for r in rows)
    a_ = out["all"]
    out["verdict"] = ("pass" if a_["kept_fraction"] is not None and a_["kept_fraction"] >= 0.5 else "fail")
    os.makedirs(RES, exist_ok=True)
    with open(f"{RES}/summary.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=1)
    for k in ("all", "covered", "uncovered"):
        b = out[k]
        print(f"{k:9s} n={b['n_items']:3d} A {b['pass1_A']:.3f} B {b['pass1_B']:.3f} R {b['pass1_R']:.3f} "
              f"R-A {b['R-A']:+.3f} {tuple(round(x, 3) for x in b['R-A_ci95'])} kept {b['kept_fraction']}")
    print("verdict (all items, point estimate):", out["verdict"])


def _store_docs_tags():
    sys.path.insert(0, HERE)
    import retriever
    return [c for c in retriever.build_store() if c["kind"] == "docs"]


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate"); g.add_argument("--port", type=int, default=8087)
    g.add_argument("--samples", default="0"); g.add_argument("--workers", type=int, default=3)
    g = sub.add_parser("score"); g.add_argument("--workers", type=int, default=4)
    sub.add_parser("analyze")
    a = p.parse_args()
    return {"generate": screen.cmd_generate, "score": screen.cmd_score, "analyze": cmd_analyze}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
