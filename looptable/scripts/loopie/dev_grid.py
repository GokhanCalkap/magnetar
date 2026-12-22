"""S3: dev runs for the table and LoRA, dev passages only.

Usage: dev_grid.py STAGE SPEC_JSON [--tokens N] [--deadline "YYYY-MM-DD HH:MM"] [--est-run-min M] [--base]
SPEC_JSON is a list of runs, e.g. [{"name": "t_lr1e-3", "arm": "table", "lr": 1e-3, "layer": 2, "site": "layer",
"gate_bias": -4, "rows_log2": 18}, {"name": "lora_r16_lr3e-4", "arm": "lora", "rank": 16, "lr": 3e-4}].
Every run trains on the first N tokens of the training stream (batch 4 x 1024, half text half code), is scored on
the 400 dev passages (same order and batch layout as the base), and is then removed, so the model is the frozen
base again. With --base, the base is scored first at batch 8 twice (is scoring deterministic?) and at batch 4 (the noise
floor of a different batch layout).
Before each run, the job checks that its estimated end (est-run-min x 1.2) is before the deadline; otherwise it
stops and says so. Output: $LOOPTABLE_DATA/runs/loopie_dev/STAGE/*.json (per-passage NLL kept for paired analysis).
"""

import argparse
import datetime as dt
import json
import os
import sys
import time
from zoneinfo import ZoneInfo

import torch

from looptable import xrun

TR = ZoneInfo("Europe/Istanbul")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("spec")
    ap.add_argument("--tokens", type=int, default=1_048_576)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--deadline", default=None)
    ap.add_argument("--est-run-min", type=float, default=None)
    ap.add_argument("--base", action="store_true")
    a = ap.parse_args()
    out = f"{xrun.DATA}/runs/loopie_dev/{a.stage}"
    os.makedirs(out, exist_ok=True)
    spec = json.loads(open(a.spec).read()) if os.path.exists(a.spec) else json.loads(a.spec)
    deadline = dt.datetime.strptime(a.deadline, "%Y-%m-%d %H:%M").replace(tzinfo=TR) if a.deadline else None

    other = xrun.other_gpu_users_gb()
    xrun.log(f"other GPU processes hold {other:.2f} GB")
    if other > 2:
        sys.exit("stop: another process holds more than 2 GB of GPU memory")
    tok, model = xrun.load()
    canon = xrun.canon_map(tok)
    ps = xrun.eval_passages("dev")
    if a.base:
        t = time.time()
        b8 = xrun.passage_nll(model, ps, batch=8)
        b8_again = xrun.passage_nll(model, ps, batch=8)
        b4 = xrun.passage_nll(model, ps, batch=4)
        rec = {"name": "base", "dev_nll_b8": b8, "dev_nll_b4": b4, "dev": xrun.summarize_nll(ps, b8),
               "repeat_b8_identical": b8 == b8_again,
               "repeat_b8_max_abs_diff": max(abs(a[0] - b[0]) for a, b in zip(b8, b8_again)),
               "dev_b4": xrun.summarize_nll(ps, b4), "score_s": round(time.time() - t), **xrun.gpu_state()}
        json.dump(rec, open(f"{out}/base.json", "w"))
        xrun.log("base", rec["dev"], "batch 4:", rec["dev_b4"])
    stream = xrun.TrainStream(batch=a.batch)
    for r in spec:
        now = dt.datetime.now(TR)
        if deadline is not None and a.est_run_min is not None:
            end = now + dt.timedelta(minutes=a.est_run_min * 1.2)
            if end > deadline:
                xrun.log(f"not starting {r['name']}: estimated end {end:%H:%M} is after the deadline {deadline:%H:%M}")
                json.dump({"name": r["name"], "skipped": "deadline", "at": now.isoformat()},
                          open(f"{out}/{r['name']}.skipped.json", "w"))
                break
        xrun.log("run", json.dumps(r))
        torch.manual_seed(r.get("seed", 0))
        if r["arm"] == "table":
            arm = xrun.TableArm(model, canon, rows_log2=r.get("rows_log2", 18), layer=r.get("layer", 2),
                                site=r.get("site", "layer"), gate_bias=r.get("gate_bias", -4.0), lr=r["lr"],
                                row_lr_mult=r.get("row_lr_mult", 10.0), seed=r.get("seed", 0))
        else:
            arm = xrun.LoRAArm(model, rank=r.get("rank", 16), lr=r["lr"], seed=r.get("seed", 0))
        rec = {"spec": r, "cfg": arm.cfg, "start": now.isoformat()}
        rec["train"] = xrun.train(model, arm, stream, a.tokens, out)
        arm.begin_eval()
        t = time.time()
        nll = xrun.passage_nll(model, ps, batch=8)
        arm.end_eval()
        rec["dev_nll"] = nll
        rec["dev"] = xrun.summarize_nll(ps, nll)
        rec["score_s"] = round(time.time() - t)
        rec["end"] = dt.datetime.now(TR).isoformat()
        rec.update(xrun.gpu_state())
        json.dump(rec, open(f"{out}/{r['name']}.json", "w"))
        xrun.log("result", r["name"], rec["dev"], f"train {rec['train']['train_s']} s")
        # remove the arm: the model is the frozen base again
        if r["arm"] == "table":
            arm.att.remove()
        else:
            for layer in model.model.layers:
                at = layer.self_attn
                for nm in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    setattr(at, nm, getattr(at, nm).base)
        del arm
        torch.cuda.empty_cache()
    xrun.log("done")


if __name__ == "__main__":
    main()
