"""S6: read the final evaluation of the Loopie round by the rules of prereg/loopie.yaml (H1 to H4, outcome).

Needs runs/loopie_final/{base,ARM}/eval.json (final_eval.py) and, for H4, runs/loopie_final/speed.json.
Arms whose evaluation is missing are listed as missing; a hypothesis that needs them is "not yet testable".
Output: $LOOPTABLE_DATA/runs/loopie_final/analysis.json (and printed).
"""

import json
import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_dev import gains  # noqa: E402

DATA = os.environ.get("LOOPTABLE_DATA", os.path.expanduser("~/looptable-data"))
FINAL = f"{DATA}/runs/loopie_final"
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load(arm):
    p = f"{FINAL}/{arm}/eval.json"
    return json.load(open(p)) if os.path.exists(p) else None


def item_diff_ci(a, b, n_boot=2000, seed=0):
    """Paired bootstrap of the accuracy difference b - a (0/1 per item)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    d = b[idx].mean(1) - a[idx].mean(1)
    return {"diff": float(b.mean() - a.mean()), "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5))}


def main():
    pre = yaml.safe_load(open(f"{REPO}/prereg/loopie.yaml"))
    ev = json.load(open(f"{DATA}/data/loopie/eval.json"))
    dom_h = np.array([p["domain"] for p in ev["heldout"]])
    dom_d = np.array([p["domain"] for p in ev["dev"]])
    base = load("base")
    if base is None:
        sys.exit("base not evaluated")
    out = {"noise_floor_b4_vs_b8": gains(base["heldout_nll"], base["heldout_nll_b4"], dom_h), "arms": {}, "missing": []}
    bg = base["guard"]
    for arm in pre["arms"]:
        r = load(arm)
        if r is None:
            out["missing"].append(arm)
            continue
        g = r["guard"]
        out["arms"][arm] = {
            "heldout_gain": gains(base["heldout_nll"], r["heldout_nll"], dom_h),
            "dev_gain": gains(base["dev_nll"], r["dev_nll"], dom_d),
            "heldout": r["heldout"],
            "wikitext_ppl_ratio": g["wikitext_ppl"] / bg["wikitext_ppl"],
            "arc_norm": item_diff_ci([x["norm"] == x["gold"] for x in bg["arc"]], [x["norm"] == x["gold"] for x in g["arc"]]),
            "mmlu": item_diff_ci([x["raw"] == x["gold"] for x in bg["mmlu"]], [x["raw"] == x["gold"] for x in g["mmlu"]]),
        }
    tables = [a for a in pre["arms"] if pre["arms"][a]["arm"] == "table"]
    have = [a for a in tables if a in out["arms"]]
    hyp = {}
    if len(have) < len(tables):
        hyp["note"] = f"tables not yet evaluated: {[a for a in tables if a not in have]}"
    if have:
        best_g = max(out["arms"][a]["dev_gain"]["mean"]["gain"] for a in have)
        tied = [a for a in have if out["arms"][a]["dev_gain"]["mean"]["gain"] >= best_g - 0.003]
        best = min(tied, key=lambda a: pre["arms"][a]["rows_log2"])
        b = out["arms"][best]
        hm = b["heldout_gain"]["mean"]
        hyp["best_table"] = best
        hyp["best_table_complete"] = len(have) == len(tables)
        hyp["H1"] = {"holds": hm["gain"] >= 0.03 and hm["lo"] > 0.01, **hm}
        hyp["H2"] = {"holds": b["wikitext_ppl_ratio"] <= 1.02 and b["arc_norm"]["diff"] >= -0.02 and b["mmlu"]["diff"] >= -0.02,
                     "wikitext_ppl_ratio": b["wikitext_ppl_ratio"], "arc_norm_diff": b["arc_norm"], "mmlu_diff": b["mmlu"]}
    small, large = "table_2e18", pre["speed"]["table_arm"]
    if small in out["arms"] and large in out["arms"] and small != large:
        rng = np.random.default_rng(0)
        bh = np.asarray(base["heldout_nll"], float)
        s_ = np.asarray(load(small)["heldout_nll"], float)
        l_ = np.asarray(load(large)["heldout_nll"], float)
        diffs, point = [], 0.0
        boots = np.zeros(2000)
        for d in ("text", "code"):
            m = dom_h == d
            gs = lambda arr, i: 1 - np.exp((arr[m, 0][i].sum(-1) - bh[m, 0][i].sum(-1)) / bh[m, 1][i].sum(-1))  # noqa: E731
            allidx = np.arange(m.sum())
            point += (gs(l_, allidx) - gs(s_, allidx)) / 2
            idx = rng.integers(0, m.sum(), size=(2000, m.sum()))
            boots += (gs(l_, idx) - gs(s_, idx)) / 2
        hyp["H3"] = {"holds": float(np.percentile(boots, 2.5)) > 0, "diff": float(point),
                     "lo": float(np.percentile(boots, 2.5)), "hi": float(np.percentile(boots, 97.5)), "large": large}
    if os.path.exists(f"{FINAL}/speed.json"):
        sp = json.load(open(f"{FINAL}/speed.json"))
        hyp["H4"] = {"holds": sp["slowdown"] <= 0.10, "slowdown": sp["slowdown"], "base_tok_per_s": sp["base_tok_per_s"],
                     "table_ssd_tok_per_s": sp["table_ssd_tok_per_s"]}
    if "H1" in hyp and "H2" in hyp and hyp.get("best_table_complete"):
        hyp["outcome"] = "hope" if hyp["H1"]["holds"] and hyp["H2"]["holds"] else (
            "negative" if not hyp["H1"]["holds"] else "mixed")
        hyp["ssd_claim"] = bool(hyp.get("H3", {}).get("holds") and hyp.get("H4", {}).get("holds"))
    out["hypotheses"] = hyp
    json.dump(out, open(f"{FINAL}/analysis.json", "w"), indent=1)
    print(json.dumps(hyp, indent=1))
    for a, v in out["arms"].items():
        g = v["heldout_gain"]["mean"]
        print(f"{a:12s} held-out gain {g['gain'] * 100:+.2f} % [{g['lo'] * 100:+.2f}, {g['hi'] * 100:+.2f}]  "
              f"WikiText x{v['wikitext_ppl_ratio']:.3f}  ARC {v['arc_norm']['diff'] * 100:+.1f}  MMLU {v['mmlu']['diff'] * 100:+.1f}")


if __name__ == "__main__":
    main()
