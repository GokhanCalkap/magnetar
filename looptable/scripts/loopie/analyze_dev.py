"""Summarise dev runs (S3): for every run, the perplexity gain against the base on the dev passages, per domain and
averaged (H1's measure), with paired bootstrap intervals over passages; and the scoring
noise floor (the base scored at batch 8 against batch 4).

gain(domain) = 1 - ppl_arm / ppl_base, ppl = exp(sum NLL / tokens) over that domain's passages;
gain = mean of the text and code gains. Bootstrap: passages resampled within each domain, the same resample for
both arms (paired), 2,000 resamples, seed 0.
Usage: analyze_dev.py STAGE [STAGE...]   Output: $LOOPTABLE_DATA/runs/loopie_dev/summary.json (and printed)
"""

import glob
import json
import os
import sys

import numpy as np

DATA = os.environ.get("LOOPTABLE_DATA", os.path.expanduser("~/looptable-data"))
DEV = f"{DATA}/runs/loopie_dev"


def gains(base, arm, domains, n_boot=2000, seed=0):
    base, arm = np.asarray(base, dtype=float), np.asarray(arm, dtype=float)
    rng = np.random.default_rng(seed)
    out, boots = {}, []
    for d in ("text", "code"):
        m = domains == d
        bs, bn = base[m, 0], base[m, 1]
        as_ = arm[m, 0]
        g = 1 - np.exp((as_.sum() - bs.sum()) / bn.sum())
        idx = rng.integers(0, m.sum(), size=(n_boot, m.sum()))
        gb = 1 - np.exp((as_[idx].sum(1) - bs[idx].sum(1)) / bn[idx].sum(1))
        out[d] = {"gain": g, "lo": float(np.percentile(gb, 2.5)), "hi": float(np.percentile(gb, 97.5))}
        boots.append(gb)
    mb = (boots[0] + boots[1]) / 2
    out["mean"] = {"gain": (out["text"]["gain"] + out["code"]["gain"]) / 2, "lo": float(np.percentile(mb, 2.5)),
                   "hi": float(np.percentile(mb, 97.5))}
    return out


def main():
    stages = sys.argv[1:] or sorted(os.path.basename(p) for p in glob.glob(f"{DEV}/*") if os.path.isdir(p))
    ev = json.load(open(f"{DATA}/data/loopie/eval.json"))["dev"]
    domains = np.array([p["domain"] for p in ev])
    base = None
    for s in stages:
        if os.path.exists(f"{DEV}/{s}/base.json"):
            base = json.load(open(f"{DEV}/{s}/base.json"))
    if base is None:
        sys.exit("no base.json found")
    summ = {"base": base["dev"], "noise_floor_b4_vs_b8": gains(base["dev_nll_b8"], base["dev_nll_b4"], domains),
            "runs": {}}
    for s in stages:
        for f in sorted(glob.glob(f"{DEV}/{s}/*.json")):
            name = os.path.basename(f)[:-5]
            if name == "base" or name.endswith(".skipped"):
                continue
            r = json.load(open(f))
            g = gains(base["dev_nll_b8"], r["dev_nll"], domains)
            summ["runs"][f"{s}/{name}"] = {"cfg": r["cfg"], "gain": g, "dev": r["dev"],
                                           "train_s": r["train"]["train_s"], "tokens": r["train"]["tokens"],
                                           "final_loss": r["train"]["curve"][-1]["loss"],
                                           "tok_per_s": r["train"]["curve"][-1]["tok_per_s"],
                                           "temp_c": r["train"]["curve"][-1].get("temp_c")}
    json.dump(summ, open(f"{DEV}/summary.json", "w"), indent=1)
    nf = summ["noise_floor_b4_vs_b8"]["mean"]
    print(f"base dev ppl: text {base['dev']['text']['ppl']:.3f}, code {base['dev']['code']['ppl']:.3f}")
    print(f"noise floor (batch 4 vs 8): mean gain {nf['gain'] * 100:+.3f} % [{nf['lo'] * 100:+.3f}, {nf['hi'] * 100:+.3f}]")
    for k, v in summ["runs"].items():
        g = v["gain"]
        print(f"{k:40s} mean {g['mean']['gain'] * 100:+.2f} % [{g['mean']['lo'] * 100:+.2f}, {g['mean']['hi'] * 100:+.2f}]"
              f"  text {g['text']['gain'] * 100:+.2f}  code {g['code']['gain'] * 100:+.2f}  loss {v['final_loss']:.3f}"
              f"  {v['tok_per_s']:.0f} tok/s  {v['train_s']} s  {v['temp_c']} C")


if __name__ == "__main__":
    main()
