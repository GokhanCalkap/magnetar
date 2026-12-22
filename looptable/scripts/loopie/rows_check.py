"""Follow-up check (prereg/rows_check.yaml): score the best table's trained head with its rows reset to their
initial values, and with its trained rows shuffled, on the held-out passages.

Usage: rows_check.py
Refuses to run with uncommitted changes. Output: $LOOPTABLE_DATA/runs/loopie_final/rows_check.json
"""

import json
import os
import subprocess
import sys
import time

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_dev import gains  # noqa: E402

from looptable import xrun, xtable  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FINAL = f"{xrun.DATA}/runs/loopie_final"


def git(*a):
    return subprocess.check_output(["git", "-C", REPO, *a]).decode().strip()


def attach(model, canon, d, rows_fp32):
    """The same path as final_eval.load_table (store in VRAM for 2^18 rows), with the given rows."""
    ck = torch.load(f"{d}/table_head.pt")
    c = ck["cfg"]
    h = xtable.Hasher(canon, rows=2 ** c["rows_log2"], heads=c["heads"], seed=c["seed"]).to("cuda")
    head = xtable.TableHead(model.config.hidden_size, h.n_tables, c["dim"], c["gate_bias"]).cuda()
    head.load_state_dict(ck["head"])
    store = xtable.GPUStore(rows_fp32.to(torch.bfloat16))
    return xtable.LoopieTable(model, h, head, layer=c["layer"], site=c["site"], store=store), c


def main():
    if git("status", "--porcelain"):
        sys.exit("stop: uncommitted changes in the repository")
    pre = yaml.safe_load(open(f"{REPO}/prereg/rows_check.yaml"))
    arm = pre["table"]
    d = f"{FINAL}/{arm}"
    other = xrun.other_gpu_users_gb()
    xrun.log(f"other GPU processes hold {other:.2f} GB")
    if other > 2:
        sys.exit("stop: another process holds more than 2 GB of GPU memory")
    tok, model = xrun.load()
    canon = xrun.canon_map(tok)
    ps = xrun.eval_passages("heldout")
    dom = np.array([p["domain"] for p in ps])
    base = json.load(open(f"{FINAL}/base/eval.json"))["heldout_nll"]
    trained_eval = json.load(open(f"{d}/eval.json"))
    trained_gain = gains(base, trained_eval["heldout_nll"], dom)["mean"]["gain"]
    trained = torch.from_numpy(np.load(f"{d}/table_rows_fp32.npy"))
    c = torch.load(f"{d}/table_head.pt")["cfg"]
    rec = {"table": arm, "commit": git("rev-parse", "HEAD"), "start": time.strftime("%Y-%m-%d %H:%M:%S"),
           "trained_gain": trained_gain, "variants": {}}
    for name in pre["variants"]:
        if name == "reset":
            rows = xtable.init_rows(trained.shape[0], trained.shape[1], seed=c["seed"] + 1)
        else:
            perm = torch.randperm(trained.shape[0], generator=torch.Generator().manual_seed(0))
            rows = trained[perm]
        xrun.log(name, "rows changed from trained:", float((rows - trained).abs().mean()))
        att, _ = attach(model, canon, d, rows)
        t = time.time()
        nll = xrun.passage_nll(model, ps, batch=8)
        att.remove()
        g = gains(base, nll, dom)
        share = g["mean"]["gain"] / trained_gain
        rec["variants"][name] = {"heldout_nll": nll, "heldout": xrun.summarize_nll(ps, nll), "gain": g,
                                 "share": share, "seconds": round(time.time() - t), **xrun.gpu_state()}
        xrun.log(name, f"held-out mean gain {100 * g['mean']['gain']:+.2f} % "
                       f"[{100 * g['mean']['lo']:+.2f}, {100 * g['mean']['hi']:+.2f}], share {share:.3f}", xrun.gpu_state())
    s = rec["variants"]["reset"]["share"]
    rec["reading"] = "rows" if s <= 0.2 else ("dense" if s >= 0.5 else "both")
    rec["end"] = time.strftime("%Y-%m-%d %H:%M:%S")
    json.dump(rec, open(f"{FINAL}/rows_check.json", "w"))
    xrun.log("reading:", rec["reading"])
    xrun.log("done")


if __name__ == "__main__":
    main()
