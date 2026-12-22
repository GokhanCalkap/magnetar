"""Check A (2026-12-03, after the S result): does the patched llama.cpp give the same token log-probabilities when it
decodes token by token (llama-server generation, 3 slots at once and 1 at a time) as when it reads the same tokens in
one pass (teachercap, the path that was checked against PyTorch)? Run for the base GGUF (noise floor) and the table GGUF.

  python scripts/table/check_decode.py gen --name NAME --port 8087      # llama-server must be up; writes OUT/gen.json
  python scripts/table/check_decode.py tcinput --name NAME              # OUT/tc_input.txt for teachercap
  python scripts/table/check_decode.py compare --names base,table       # results/phase2_s/check_decode.json

OUT = runs/check_decode/NAME. Prompts: the student prefix (task prompt, no docs) of the first 3 validation groups
(results/phase2_s/train_split.json) plus the first 2 tokens of their first training text (the assistant message and
thinking markers). Sampling: temp 1, top_k 0, top_p 1, min_p 0, fixed seeds, 256 tokens; the server's logprob is the
softmax of the raw logits (post_sampling_probs false).
"""
import argparse
import json
import os
import sys
import threading
import urllib.request

import numpy as np

N_PREDICT = 256


def out_dir(name):
    d = f"runs/check_decode/{name}"
    os.makedirs(d, exist_ok=True)
    return d


def prompts():
    val = json.load(open("results/phase2_s/train_split.json"))["val_groups"][:3]
    res, cur, lines = {}, None, open("data/teacher/s/student.txt").read().splitlines()
    i = 0
    while i < len(lines):
        if lines[i].startswith("G "):
            cur = lines[i][2:].strip()
            prefix = [int(x) for x in lines[i + 1].split()]
            i += 2
            if cur in val and cur not in res:
                text = [int(x) for x in lines[i + 1].split()] if i + 1 < len(lines) and lines[i].startswith("T ") else []
                res[cur] = prefix + text[:2]
        else:
            i += 1
    return [(g, res[g]) for g in val]


def post(port, body):
    r = urllib.request.Request(f"http://127.0.0.1:{port}/completion", data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=3600).read())


def one(port, prompt, seed):
    body = dict(prompt=prompt, n_predict=N_PREDICT, temperature=1.0, top_k=0, top_p=1.0, min_p=0.0, seed=seed,
                n_probs=1, post_sampling_probs=False, cache_prompt=False, return_tokens=True)
    r = post(port, body)
    cp = r["completion_probabilities"]
    return {"ids": [e["id"] for e in cp], "logprobs": [e["logprob"] for e in cp]}


def cmd_gen(a):
    ps = prompts()
    out = {"parallel": {}, "serial": {}}
    res = {}

    def run(g, p, k):
        res[g] = one(a.port, p, 7000 + k)
    th = [threading.Thread(target=run, args=(g, p, k)) for k, (g, p) in enumerate(ps)]
    [t.start() for t in th]
    [t.join() for t in th]
    for g, p in ps:
        out["parallel"][g] = dict(prompt=p, **res[g])
    for k, (g, p) in enumerate(ps):
        out["serial"][g] = dict(prompt=p, **one(a.port, p, 8000 + k))
    json.dump(out, open(f"{out_dir(a.name)}/gen.json", "w"))
    print(a.name, {m: [len(v["ids"]) for v in d.values()] for m, d in out.items()})


def cmd_tcinput(a):
    gen = json.load(open(f"{out_dir(a.name)}/gen.json"))
    with open(f"{out_dir(a.name)}/tc_input.txt", "w") as f:
        for mode, d in gen.items():
            for g, r in d.items():
                f.write(f"G {mode}|{g}\n{' '.join(map(str, r['prompt']))}\nT {mode}|{g}#gen\n{' '.join(map(str, r['ids']))}\n")


def cmd_compare(a):
    out = {}
    for name in a.names.split(","):
        d = out_dir(name)
        gen = json.load(open(f"{d}/gen.json"))
        raw = np.fromfile(f"{d}/tc.rec.bin", dtype=np.float32)
        rec = raw.reshape(-1, 3)  # -k 1: target logprob, top id (int32 bits), top logprob
        idx = {}
        for line in open(f"{d}/tc.index.txt"):
            g, t, off, n, s = line.split()
            idx[g] = (int(off), int(n))
        row = {}
        for mode, dd in gen.items():
            diffs, top1_server_sampled = [], []
            for g, r in dd.items():
                off, n = idx[f"{mode}|{g}"]
                tc = rec[off:off + n, 0]
                sv = np.array(r["logprobs"][:n], dtype=np.float32)
                diffs.append(np.abs(tc[:len(sv)] - sv))
            dif = np.concatenate(diffs)
            row[mode] = {"tokens": int(len(dif)), "max_abs": float(dif.max()), "mean_abs": float(dif.mean()),
                         "p99_abs": float(np.quantile(dif, 0.99)), "share_over_0.1": float((dif > 0.1).mean()),
                         "share_over_0.5": float((dif > 0.5).mean())}
        out[name] = row
    json.dump(out, open("results/phase2_s/check_decode.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gen", "tcinput", "compare"])
    ap.add_argument("--name")
    ap.add_argument("--names", default="base,table")
    ap.add_argument("--port", type=int, default=8087)
    a = ap.parse_args()
    {"gen": cmd_gen, "tcinput": cmd_tcinput, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
