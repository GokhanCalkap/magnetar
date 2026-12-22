"""S4: train one final arm with the pre-registered settings (prereg/loopie.yaml), on the full token budget.

Usage: final_train.py ARM   (ARM is a key of `arms` in prereg/loopie.yaml, for example table_2e18 or lora)
Refuses to run if the repository has uncommitted changes or if the prereg file is not in the pushed history.
Output: $LOOPTABLE_DATA/runs/loopie_final/ARM/ (table_head.pt + table_rows_fp32.npy, or lora.pt; train.json).
"""

import json
import os
import subprocess
import sys
import time

import torch
import yaml

from looptable import xrun

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def git(*a):
    return subprocess.check_output(["git", "-C", REPO, *a]).decode().strip()


def main():
    arm_name = sys.argv[1]
    if git("status", "--porcelain"):
        sys.exit("stop: uncommitted changes in the repository")
    pushed = git("branch", "-r", "--contains", git("log", "-n1", "--format=%H", "--", "prereg/loopie.yaml"))
    if not pushed:
        sys.exit("stop: prereg/loopie.yaml is not pushed")
    pre = yaml.safe_load(open(f"{REPO}/prereg/loopie.yaml"))
    spec = pre["arms"][arm_name]
    out = f"{xrun.DATA}/runs/loopie_final/{arm_name}"
    os.makedirs(out, exist_ok=True)
    other = xrun.other_gpu_users_gb()
    xrun.log(f"other GPU processes hold {other:.2f} GB")
    if other > 2:
        sys.exit("stop: another process holds more than 2 GB of GPU memory")
    tok, model = xrun.load()
    canon = xrun.canon_map(tok)
    torch.manual_seed(spec.get("seed", 0))
    if spec["arm"] == "table":
        master = f"{out}/master_rows.npy" if spec["rows_log2"] >= 22 else None  # 8.6 GB: memory-mapped
        arm = xrun.TableArm(model, canon, rows_log2=spec["rows_log2"], layer=spec["layer"], site=spec["site"],
                            gate_bias=spec["gate_bias"], lr=spec["lr"], row_lr_mult=spec["row_lr_mult"],
                            seed=spec.get("seed", 0), master_path=master)
    else:
        arm = xrun.LoRAArm(model, rank=spec["rank"], lr=spec["lr"], seed=spec.get("seed", 0))
    stream = xrun.TrainStream(batch=pre["training"]["batch"], seq=pre["training"]["seq"])
    rec = {"arm": arm_name, "spec": spec, "cfg": arm.cfg, "commit": git("rev-parse", "HEAD"),
           "start": time.strftime("%Y-%m-%d %H:%M:%S")}
    rec["train"] = xrun.train(model, arm, stream, pre["training"]["tokens"], out)
    arm.save(out)
    rec["end"] = time.strftime("%Y-%m-%d %H:%M:%S")
    json.dump(rec, open(f"{out}/train.json", "w"), indent=1)
    xrun.log("done", arm_name, rec["train"]["train_s"], "s")


if __name__ == "__main__":
    main()
