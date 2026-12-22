"""Analyse a final run against its pre-registration (CPU only).

Usage: analyze.py prereg/first.yaml
Writes runs/<run_name>/analysis.json and prints a Markdown summary. Every number in the result notes comes from
analysis.json or the files it reads.
"""

import json
import sys
from pathlib import Path

import numpy as np
import yaml

from looptable.experiment import bootstrap_mean, diff_of_diffs, paired_diff
from looptable.ouro import DATA_DIR


def load_rows(run, arm):
    p = run / f"rows_{arm}.jsonl"
    if not p.exists():
        return None
    return [json.loads(x) for x in p.read_text().splitlines()]


def vec(rows, loops, hop):
    sel = sorted((r for r in rows if r["loops"] == loops and r["hop"] == hop), key=lambda r: r["qid"])
    return [r["qid"] for r in sel], np.array([r["correct"] for r in sel], dtype=float)


def pct(x):
    return round(100 * x, 1)


def verdict_threshold(mean, lo, hi, bar_mean, bar_lo):
    """holds: mean >= bar_mean and lo > bar_lo; inside the noise: the interval contains 0; fails: otherwise."""
    if mean >= bar_mean and lo > bar_lo:
        return "holds"
    if lo <= 0 <= hi:
        return "inside the noise"
    return "fails"


def main(prereg_path):
    pre = yaml.safe_load(Path(prereg_path).read_text())
    run = DATA_DIR / "runs" / pre["run_name"]
    B = pre["analysis"]["bootstrap"]
    seed = pre["analysis"]["seed"]
    arms = {a: load_rows(run, a) for a in ["A0", "A1", "A2", "A3"]}
    loops = pre["eval"]["loops"]
    out = {"accuracy": {}, "hypotheses": {}, "guard": {}, "cost": {}}

    # accuracy table with intervals
    for a, rows in arms.items():
        if rows is None:
            continue
        for T in loops:
            for hop in (1, 2):
                _, v = vec(rows, T, hop)
                m, lo, hi = bootstrap_mean(v, n=B, seed=seed)
                out["accuracy"][f"{a}|T{T}|hop{hop}"] = {"n": len(v), "acc": pct(m), "lo": pct(lo), "hi": pct(hi)}

    # guard
    for a in ["A0", "A2", "A3"]:
        p = run / f"guard_{a}.json"
        if p.exists():
            out["guard"][a] = json.loads(p.read_text())
    if "A0" in out["guard"]:
        g0 = out["guard"]["A0"]
        for a in ["A2", "A3"]:
            if a in out["guard"]:
                g = out["guard"][a]
                d_arc = paired_diff(g["arc_per_item_norm"], g0["arc_per_item_norm"], n=B, seed=seed)
                g["ppl_ratio_vs_A0"] = round(g["wikitext_ppl"] / g0["wikitext_ppl"], 4)
                g["arc_norm_diff_vs_A0"] = [pct(x) for x in d_arc]

    # cost: prompt tokens and training
    for a, rows in arms.items():
        if rows is None:
            continue
        T4 = [r for r in rows if r["loops"] == 4]
        out["cost"][a] = {"mean_prompt_tokens": round(float(np.mean([r["prompt_tokens"] for r in T4])), 1)}
        tp = run / f"train_{a}.json"
        if tp.exists():
            t = json.loads(tp.read_text())
            out["cost"][a].update({"train_minutes": t["minutes"], "train_peak_mem_gb": t["peak_mem_gb"],
                                   "epochs": t["epochs_done"], "tokens_per_epoch": t["tokens_per_epoch"]})
    ev = [json.loads(x) for x in (run / "events.jsonl").read_text().splitlines()]
    for e in ev:
        if e["event"] == "eval_loops" and e["loops"] == 4:
            out["cost"].setdefault(e["arm"], {}).update(
                {"eval_seconds_T4": e["seconds"], "eval_peak_mem_gb_T4": e["peak_mem_gb"],
                 "gpu_temp_c_after_T4": e.get("gpu", {}).get("temp_c")})

    # exploratory: completion in the training wording, dev people, every loop count
    out["exploratory_dev_cloze"] = {}
    for a in ["A0", "A2", "A3"]:
        p = run / f"devcloze_{a}.json"
        if p.exists():
            d = json.loads(p.read_text())
            out["exploratory_dev_cloze"][a] = {}
            for T in loops:
                m, lo, hi = bootstrap_mean(d[f"T{T}"]["hits"], n=B, seed=seed)
                out["exploratory_dev_cloze"][a][f"T{T}"] = [pct(m), pct(lo), pct(hi)]
            if "T2" in d and "T4" in d:
                gm = paired_diff(d["T4"]["hits"], d["T2"]["hits"], n=B, seed=seed)
                out["exploratory_dev_cloze"][a]["gain_T2_to_T4"] = [pct(x) for x in gm]

    # per attribute at T = 4 (descriptive)
    out["by_attr_T4"] = {}
    for a, rows in arms.items():
        if rows is None:
            continue
        by = {}
        for r in rows:
            if r["loops"] == 4:
                by.setdefault(r["attr"], []).append(r["correct"])
        out["by_attr_T4"][a] = {k: pct(float(np.mean(v))) for k, v in sorted(by.items())}

    A0, A2, A3 = arms["A0"], arms["A2"], arms["A3"]
    c = pre["criteria"]
    # H1
    if A0 and A2:
        q0, a0 = vec(A0, 4, 1)
        q2, a2 = vec(A2, 4, 1)
        assert q0 == q2
        m, lo, hi = paired_diff(a2, a0, n=B, seed=seed)
        out["hypotheses"]["H1"] = {"diff_A2_minus_A0_T4_hop1": [pct(m), pct(lo), pct(hi)],
                                   "verdict": verdict_threshold(m, lo, hi, c["H1"]["min_diff"],
                                                                c["H1"]["min_lower"])}
    # H2
    if A0 and A2 and A3:
        _, a0 = vec(A0, 4, 1)
        _, a2 = vec(A2, 4, 1)
        _, a3 = vec(A3, 4, 1)
        m, lo, hi = paired_diff(a2, a3, n=B, seed=seed)
        m3, lo3, hi3 = paired_diff(a3, a0, n=B, seed=seed)
        testable = m3 >= c["H2"]["testable_min_A3_gain"]
        guard_ok = None
        if all(k in out["guard"] for k in ("A0", "A2", "A3")):
            g2, g3 = out["guard"]["A2"], out["guard"]["A3"]
            guard_ok = bool(g2["ppl_ratio_vs_A0"] <= g3["ppl_ratio_vs_A0"] + c["H2"]["ppl_ratio_tolerance"]
                            and g2["arc_norm_diff_vs_A0"][0] >= g3["arc_norm_diff_vs_A0"][0]
                            - c["H2"]["arc_tolerance_points"])
        if not testable:
            v = "not testable (A3 near the floor)"
        elif lo > c["H2"]["min_lower"] and guard_ok:
            v = "holds"
        elif lo <= 0 <= hi and guard_ok is not False:
            v = "inside the noise"
        else:
            v = "fails"
        out["hypotheses"]["H2"] = {"diff_A2_minus_A3_T4_hop1": [pct(m), pct(lo), pct(hi)],
                                   "A3_minus_A0_T4_hop1": [pct(m3), pct(lo3), pct(hi3)],
                                   "guard_A2_no_worse_than_A3": guard_ok, "verdict": v}
    # H3
    if A2 and A3:
        res = {}
        any_hold = False
        all_noise = True
        for hop in (1, 2):
            _, a2_4 = vec(A2, 4, hop)
            _, a2_2 = vec(A2, 2, hop)
            _, a3_4 = vec(A3, 4, hop)
            _, a3_2 = vec(A3, 2, hop)
            m, lo, hi = diff_of_diffs(a2_4, a2_2, a3_4, a3_2, n=B, seed=seed)
            res[f"hop{hop}"] = [pct(m), pct(lo), pct(hi)]
            any_hold |= lo > 0
            all_noise &= lo <= 0 <= hi
        v = "holds" if any_hold else ("inside the noise" if all_noise else "fails")
        out["hypotheses"]["H3"] = {"gain_T2_to_T4_A2_minus_A3": res, "verdict": v}

    h = out["hypotheses"]
    if "H1" in h:
        h1 = h["H1"]["verdict"] == "holds"
        h2 = h.get("H2", {}).get("verdict") == "holds"
        h3 = h.get("H3", {}).get("verdict") == "holds"
        out["outcome"] = "hope" if h1 and (h2 or h3) else ("negative" if not h1 else "mixed")

    (run / "analysis.json").write_text(json.dumps(out, indent=1))
    # Markdown
    print("| arm | " + " | ".join(f"T={T} single" for T in loops) + " | " + " | ".join(f"T={T} two-hop" for T in loops) + " |")
    print("|---|" + "---|" * (2 * len(loops)))
    for a in ["A0", "A1", "A2", "A3"]:
        if arms[a] is None:
            continue
        cells = []
        for hop in (1, 2):
            for T in loops:
                r = out["accuracy"][f"{a}|T{T}|hop{hop}"]
                cells.append(f"{r['acc']} [{r['lo']}, {r['hi']}]")
        print(f"| {a} | " + " | ".join(cells) + " |")
    brief = {k: v for k, v in out.items() if k != "accuracy"}
    brief["guard"] = {a: {k: v for k, v in g.items() if k != "arc_per_item_norm"} for a, g in out["guard"].items()}
    print(json.dumps(brief, indent=1, default=str))


if __name__ == "__main__":
    main(sys.argv[1])
