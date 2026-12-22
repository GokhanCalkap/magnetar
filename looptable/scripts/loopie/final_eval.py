"""S5: score one arm on the held-out passages and the guard, with the settings of prereg/loopie.yaml.

Usage: final_eval.py ARM   (base, or a key of `arms` in prereg/loopie.yaml whose S4 output exists)
       final_eval.py speed (H4: generation speed of the base and of the largest table read from the SSD)
Every arm is scored on the same 1,000 held-out passages in the same order and batch layout (batch 8); the base is
also scored at batch 4 (the scoring noise floor). Refuses to run with uncommitted changes.
Output: $LOOPTABLE_DATA/runs/loopie_final/ARM/eval.json, runs/loopie_final/speed.json
"""

import json
import os
import statistics
import subprocess
import sys
import time

import numpy as np
import torch
import yaml

from looptable import loopie, xrun, xtable

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FINAL = f"{xrun.DATA}/runs/loopie_final"


def git(*a):
    return subprocess.check_output(["git", "-C", REPO, *a]).decode().strip()


def load_table(model, canon, d, store_kind="auto", file_path=None, prefetch=False):
    ck = torch.load(f"{d}/table_head.pt")
    c = ck["cfg"]
    h = xtable.Hasher(canon, rows=2 ** c["rows_log2"], heads=c["heads"], seed=c["seed"]).to("cuda")
    head = xtable.TableHead(model.config.hidden_size, h.n_tables, c["dim"], c["gate_bias"]).cuda()
    head.load_state_dict(ck["head"])
    if store_kind == "ssd":
        store = xtable.FileStore(file_path, dim=c["dim"])
    else:
        rows = torch.from_numpy(np.load(f"{d}/table_rows_fp32.npy", mmap_mode="r")[:]).to(torch.bfloat16)
        if store_kind == "auto":
            store_kind = "vram" if rows.numel() * 2 < 1.6e9 else "ram"
        store = xtable.GPUStore(rows) if store_kind == "vram" else xtable.RAMStore(rows)
        del rows
    return xtable.LoopieTable(model, h, head, layer=c["layer"], site=c["site"], store=store, prefetch=prefetch), store


def bf16_row_file(d):
    """The trained rows as a raw bf16 file (the form read from the SSD), written once next to the table."""
    path = f"{d}/table_rows_bf16.bin"
    if not os.path.exists(path):
        mm = np.load(f"{d}/table_rows_fp32.npy", mmap_mode="r")
        with open(path, "wb") as f:
            for a in range(0, mm.shape[0], 1 << 22):
                f.write(torch.from_numpy(np.ascontiguousarray(mm[a:a + (1 << 22)])).to(torch.bfloat16)
                        .view(torch.int16).numpy().tobytes())
    return path


def main():
    arm = sys.argv[1]
    if git("status", "--porcelain"):
        sys.exit("stop: uncommitted changes in the repository")
    pre = yaml.safe_load(open(f"{REPO}/prereg/loopie.yaml"))
    other = xrun.other_gpu_users_gb()
    xrun.log(f"other GPU processes hold {other:.2f} GB")
    if other > 2:
        sys.exit("stop: another process holds more than 2 GB of GPU memory")
    tok, model = xrun.load()
    canon = xrun.canon_map(tok)
    ps = xrun.eval_passages("heldout")
    rec = {"arm": arm, "commit": git("rev-parse", "HEAD"), "start": time.strftime("%Y-%m-%d %H:%M:%S")}

    if arm == "speed":
        return speed(model, canon, pre, rec)

    if arm != "base":
        spec = pre["arms"][arm]
        d = f"{FINAL}/{arm}"
        if spec["arm"] == "table":
            load_table(model, canon, d)
        else:
            ck = torch.load(f"{d}/lora.pt")
            lora = xrun.LoRAArm(model, rank=ck["cfg"]["rank"], alpha=ck["cfg"]["alpha"], lr=0.0)
            for m, a, b in zip(lora.mods, ck["a"], ck["b"]):
                m.a.data.copy_(a)
                m.b.data.copy_(b)
    # dev passages first: they name the best table (prereg: evaluation.best_table)
    dev = xrun.eval_passages("dev")
    rec["dev_nll"] = xrun.passage_nll(model, dev, batch=8)
    rec["dev"] = xrun.summarize_nll(dev, rec["dev_nll"])
    t = time.time()
    rec["heldout_nll"] = xrun.passage_nll(model, ps, batch=8)
    rec["heldout"] = xrun.summarize_nll(ps, rec["heldout_nll"])
    rec["heldout_s"] = round(time.time() - t)
    xrun.log("held-out", rec["heldout"], xrun.gpu_state())
    if arm == "base":
        rec["heldout_nll_b4"] = xrun.passage_nll(model, ps, batch=4)
        rec["heldout_b4"] = xrun.summarize_nll(ps, rec["heldout_nll_b4"])
    t = time.time()
    rec["guard"] = xrun.guard(model, tok)
    rec["guard_s"] = round(time.time() - t)
    xrun.log("guard", {k: v for k, v in rec["guard"].items() if not isinstance(v, list)})
    rec.update(xrun.gpu_state())
    rec["end"] = time.strftime("%Y-%m-%d %H:%M:%S")
    os.makedirs(f"{FINAL}/{arm}", exist_ok=True)
    json.dump(rec, open(f"{FINAL}/{arm}/eval.json", "w"))
    xrun.log("done")


def speed(model, canon, pre, rec):
    sp = pre["speed"]
    d = f"{FINAL}/{sp['table_arm']}"
    path = bf16_row_file(d)
    ps = xrun.eval_passages("dev")
    prompts = [ps[i]["ids"][:sp["prompt_tokens"]] for i in sp["prompt_passages"]]

    def gen_all(drop=None):
        secs = 0.0
        for p in prompts:
            if drop is not None:
                drop()
            _, s = loopie.greedy(model, torch.tensor([p], device="cuda"), sp["new_tokens"])
            secs += s
        return len(prompts) * sp["new_tokens"] / secs

    gen_all()  # warm-up
    runs = {"base": [], "table_ssd": []}
    for rnd in range(sp["rounds"]):
        for name in (("base", "table_ssd") if rnd % 2 == 0 else ("table_ssd", "base")):
            if name == "base":
                tps = gen_all()
            else:
                att, store = load_table(model, canon, d, store_kind="ssd", file_path=path, prefetch=sp["prefetch"])
                tps = gen_all(store.drop_cache)
                att.remove()
                store.close()
            runs[name].append({"tok_per_s": tps, **xrun.gpu_state()})
            xrun.log(name, rnd, f"{tps:.2f} tok/s", xrun.gpu_state())
    b = statistics.median(r["tok_per_s"] for r in runs["base"])
    t = statistics.median(r["tok_per_s"] for r in runs["table_ssd"])
    rec.update({"runs": runs, "base_tok_per_s": b, "table_ssd_tok_per_s": t, "slowdown": 1 - t / b,
                "end": time.strftime("%Y-%m-%d %H:%M:%S")})
    json.dump(rec, open(f"{FINAL}/speed.json", "w"), indent=1)
    xrun.log("speed", f"base {b:.2f}, table from SSD {t:.2f}, slowdown {100 * (1 - t / b):.1f} %")


if __name__ == "__main__":
    main()
