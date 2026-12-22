"""Analyse the follow-up checks F1 and F2 against prereg/followup.yaml (CPU only).

Usage: followup_analyze.py prereg/followup.yaml
Writes runs/<run_name>/analysis.json and prints a short summary. Every follow-up number in the result notes comes
from that file or the files it reads.
"""

import json
import sys
from pathlib import Path

import numpy as np
import yaml

from looptable.experiment import bootstrap_mean, paired_diff, summarize
from looptable.ouro import DATA_DIR


def rows(path):
    p = Path(path)
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else None


def vec(rs, loops, hop):
    sel = sorted((r for r in rs if r["loops"] == loops and r["hop"] == hop), key=lambda r: r["qid"])
    return [r["qid"] for r in sel], np.array([r["correct"] for r in sel], dtype=float)


def ci(x, n, seed):
    m, lo, hi = bootstrap_mean(x, n=n, seed=seed)
    return [round(100 * m, 1), round(100 * lo, 1), round(100 * hi, 1)]


def table(rs, loops, n, seed):
    return {f"hop{h}": {f"T{T}": ci(vec(rs, T, h)[1], n, seed) for T in loops} for h in (1, 2)}


def vs(rs, ref, loops, n, seed):
    out = {}
    for T in loops:
        qa, a = vec(rs, T, 1)
        qb, b = vec(ref, T, 1)
        assert qa == qb
        m, lo, hi = paired_diff(a, b, n=n, seed=seed)
        out[f"T{T}"] = [round(100 * m, 1), round(100 * lo, 1), round(100 * hi, 1)]
    return out


def main(prereg_path):
    pre = yaml.safe_load(Path(prereg_path).read_text())
    run = DATA_DIR / "runs" / pre["run_name"]
    base = DATA_DIR / "runs" / pre["base_run"]
    n, seed = pre["analysis"]["bootstrap"], pre["analysis"]["seed"]
    loops = pre["eval"]["loops"]
    a2 = rows(base / "rows_A2.jsonl")
    out = {"prereg": str(prereg_path)}

    # F1
    f1 = {}
    for v in ("V1", "V2"):
        r = json.loads((run / f"f1_{v}.json").read_text())
        g = r["guard"]
        f1[v] = {"dev_single_T4": ci(np.array(r["dev_correct"], float), n, seed),
                 "wikitext_ppl": g["wikitext_ppl"], "arc_easy_acc": g["arc_easy_acc"],
                 "arc_easy_acc_norm": g["arc_easy_acc_norm"], "damage": r["damage"],
                 "active_share_wikitext": r["active_share_wikitext"],
                 "active_share_heldout_prompts": r["active_share_heldout_prompts"]}
    out["F1"] = {"variants": f1, "choice": json.loads((run / "f1_choice.json").read_text()),
                 "verdict": json.loads((run / "f1_verdict.json").read_text())}
    r1 = rows(run / "rows_F1.jsonl")
    out["F1"]["heldout"] = table(r1, loops, n, seed)
    out["F1"]["minus_unmasked_A2_single"] = vs(r1, a2, loops, n, seed)
    out["F1"]["by_attr_T4"] = summarize([r for r in r1 if r["loops"] == 4], key=("attr",))
    chosen = out["F1"]["verdict"]["chosen"]
    g0 = json.loads((base / "guard_A0.json").read_text())["arc_per_item_norm"]
    gc = json.loads((run / f"f1_{chosen}.json").read_text())["guard"]["arc_per_item_norm"]
    out["F1"]["arc_norm_minus_base"] = [round(100 * x, 1) for x in paired_diff(gc, g0, n=n, seed=seed)]

    # F2
    r2 = rows(run / "rows_F2.jsonl")
    if r2 is not None:
        f2 = {"heldout": table(r2, loops, n, seed), "minus_final1_A2_single": vs(r2, a2, loops, n, seed),
              "by_attr_T4": summarize([r for r in r2 if r["loops"] == 4], key=("attr",)),
              "train": {k: v for k, v in json.loads((run / "train_F2.json").read_text()).items() if k != "history"}}
        g = json.loads((run / "guard_F2.json").read_text())
        f2["guard"] = {k: v for k, v in g.items() if k != "arc_per_item_norm"}
        dc = json.loads((run / "devcloze_F2.json").read_text())
        f2["dev_cloze"] = {k: ci(np.array(v["hits"], float), n, seed) for k, v in dc.items()}
        s = {T: float(vec(r2, T, 1)[1].mean()) for T in loops}
        if max(s.values()) < 0.03:
            reading = "unclear (table did not learn)"
        elif s[2] >= 0.5 * s[4]:
            reading = "artifact"
        elif s[2] < 0.02 and s[4] >= 0.08:
            reading = "needs_loops"
        else:
            reading = "unclear"
        f2["reading"] = {"single_by_T": {f"T{T}": round(100 * v, 2) for T, v in s.items()}, "reading": reading}
        rm = rows(run / "rows_F2mask.jsonl")
        if rm is not None:
            gm = json.loads((run / "guard_F2mask.json").read_text())
            f2["masked"] = {"heldout": table(rm, loops, n, seed),
                            "guard": {k: v for k, v in gm.items() if k != "arc_per_item_norm"}}
        out["F2"] = f2
    (run / "analysis.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
