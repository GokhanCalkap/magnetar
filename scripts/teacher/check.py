"""Checks of tools/logitcap/teachercap outputs (phase 2, part 3b).

usage (repository root, .venv-table python):
  check.py compare OUT_A OUT_B [--k 32] [--json FILE]   two teachercap outputs of the same input (e.g. shared prefix
                                                        vs --noshare, or CPU vs GPU)
  check.py fullref INPUT TEXT_ID OUT_REF                 write a one-text token file for tools/logitcap (full logits):
                                                        OUT_REF.tokens.txt = prefix + text tokens
  check.py vsfull OUT_A TEXT_ID OUT_REF [--k 32]         teachercap records of TEXT_ID vs log-softmax/top-K computed
                                                        here from logitcap's full logits (OUT_REF.logits.bin)
  check.py stats OUT                                     perplexity summary of one output
  check.py full OUT [--input-json data/teacher/s/input.json] [--json FILE]   after the full run: completeness, NLL
                                                        per domain and area
Numbers: target log-prob differences (max, mean abs), top-1 agreement, top-K id-set overlap, and the KL divergence
between the two top-K distributions (each renormalised over its own K tokens; the training target, see ARTICLE.md).
"""
import argparse
import json
import math
import os
import sys

import numpy as np


def load(out, k=32):
    idx = []
    with open(out + ".index.txt") as f:
        for line in f:
            g, t, off, n, s = line.split()
            idx.append((g, t, int(off), int(n), float(s)))
    w = 1 + 2 * k
    raw = np.fromfile(out + ".rec.bin", dtype=np.float32)
    raw = raw.reshape(-1, w)
    return idx, raw


def split(raw, k):
    tgt = raw[:, 0]
    ids = raw[:, 1:1 + k].view(np.int32)
    lps = raw[:, 1 + k:]
    return tgt, ids, lps


def topk_kl(lp_a, lp_b):
    """KL(a || b) of top-K distributions, each renormalised; per row."""
    pa = np.exp(lp_a - np.logaddexp.reduce(lp_a, axis=1, keepdims=True))
    pb = np.exp(lp_b - np.logaddexp.reduce(lp_b, axis=1, keepdims=True))
    return pa, pb


def compare_arrays(ta, ia, la, tb, ib, lb):
    n = len(ta)
    d = np.abs(ta - tb)
    top1 = float(np.mean(ia[:, 0] == ib[:, 0]))
    overlap = np.mean([len(set(ia[i]) & set(ib[i])) / ia.shape[1] for i in range(n)])
    # KL over the union approximated on a's ids: map b's logprobs onto a's ids (missing -> b's K-th value)
    kl = np.zeros(n)
    for i in range(n):
        mb = dict(zip(ib[i].tolist(), lb[i].tolist()))
        floor = lb[i, -1]
        qa = la[i] - np.logaddexp.reduce(la[i])
        qb_raw = np.array([mb.get(t, floor) for t in ia[i].tolist()])
        qb = qb_raw - np.logaddexp.reduce(qb_raw)
        kl[i] = float(np.sum(np.exp(qa) * (qa - qb)))
    return {"positions": int(n), "target_lp_max_abs_diff": float(d.max()), "target_lp_mean_abs_diff": float(d.mean()),
            "top1_agree": top1, "topk_overlap": float(overlap), "topk_kl_mean": float(kl.mean()),
            "topk_kl_max": float(kl.max()), "nll_a": float(-ta.mean()), "nll_b": float(-tb.mean())}


def cmd_compare(a):
    ia_, ra = load(a.a, a.k)
    ib_, rb = load(a.b, a.k)
    mb = {(g, t): (off, n) for g, t, off, n, _ in ib_}
    rows_a, rows_b = [], []
    per = []
    for g, t, off, n, _ in ia_:
        if (g, t) not in mb:
            continue
        offb, nb = mb[(g, t)]
        if nb != n:
            sys.exit(f"{t}: {n} vs {nb} records")
        rows_a.append(ra[off:off + n])
        rows_b.append(rb[offb:offb + n])
        per.append(t)
    A = np.concatenate(rows_a)
    B = np.concatenate(rows_b)
    res = compare_arrays(*split(A, a.k), *split(B, a.k))
    res["texts"] = len(per)
    print(json.dumps(res, indent=1))
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"a": a.a, "b": a.b, **res}, f, indent=1)


def read_input(path):
    groups = []
    with open(path) as f:
        lines = f.read().split("\n")
    i = 0
    while i < len(lines):
        if lines[i].startswith("G "):
            groups.append({"id": lines[i][2:], "prefix": list(map(int, lines[i + 1].split())), "texts": []})
            i += 2
        elif lines[i].startswith("T "):
            groups[-1]["texts"].append((lines[i][2:], list(map(int, lines[i + 1].split()))))
            i += 2
        else:
            i += 1
    return groups


def find_text(path, tid):
    for g in read_input(path):
        for t, toks in g["texts"]:
            if t == tid:
                return g["prefix"], toks
    sys.exit(f"{tid} not in {path}")


def cmd_fullref(a):
    p, t = find_text(a.input, a.text_id)
    with open(a.out_ref + ".tokens.txt", "w") as f:
        f.write(" ".join(map(str, p + t)) + "\n")
    print(f"prefix {len(p)} text {len(t)} -> {a.out_ref}.tokens.txt")


def cmd_vsfull(a):
    idx, raw = load(a.a, a.k)
    ent = [e for e in idx if e[1] == a.text_id]
    if not ent:
        sys.exit("text not in output")
    _, _, off, n, _ = ent[0]
    toks = list(map(int, open(a.out_ref + ".tokens.txt").read().split()))
    meta = open(a.out_ref + ".meta.txt").read().split()
    nv = int(meta[-1])
    P = len(toks) - n
    lg = np.memmap(a.out_ref + ".logits.bin", dtype=np.float32, mode="r").reshape(-1, nv)
    tg, ids, lps = [], [], []
    for j in range(n):
        row = lg[P - 1 + j].astype(np.float64)
        lse = np.logaddexp.reduce(row)
        tg.append(row[toks[P + j]] - lse)
        top = np.argsort(-row, kind="stable")[: a.k]
        ids.append(top)
        lps.append(row[top] - lse)
    R = raw[off:off + n]
    res = compare_arrays(*split(R, a.k), np.array(tg, np.float32), np.array(ids, np.int32), np.array(lps, np.float32))
    print(json.dumps(res, indent=1))
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"a": a.a, "ref": a.out_ref, "text": a.text_id, **res}, f, indent=1)


def cmd_stats(a):
    idx, raw = load(a.out, a.k)
    tot_n = sum(e[3] for e in idx)
    tot_s = sum(e[4] for e in idx)
    print(json.dumps({"texts": len(idx), "positions": tot_n, "nll": -tot_s / tot_n, "ppl": math.exp(-tot_s / tot_n)},
                     indent=1))


def cmd_full(a):
    """after the full run: every text present with as many records as target tokens; NLL per domain and area"""
    idx, raw = load(a.out, a.k)
    meta = json.load(open(a.input_json))
    want = {t["id"]: (g["domain"], g["area"], t["tokens"]) for g in meta["groups"] for t in g["texts"]}
    have = {t: (n, s) for g, t, off, n, s in idx}
    missing = sorted(set(want) - set(have))
    wrong = sorted(t for t in have if t in want and have[t][0] != want[t][2])
    agg = {}
    for t, (n, s) in have.items():
        if t not in want:
            continue
        d, ar, _ = want[t]
        for key in ("all", f"domain/{d}", f"area/{ar}"):
            x = agg.setdefault(key, [0, 0.0, 0])
            x[0] += n; x[1] += s; x[2] += 1
    res = {"texts_expected": len(want), "texts_present": len(have), "missing": len(missing), "count_mismatch": len(wrong),
           "records": int(raw.shape[0]), "finite": bool(np.isfinite(raw[:, 0]).all()),
           "nll": {k: {"texts": v[2], "tokens": v[0], "nll": -v[1] / v[0]} for k, v in sorted(agg.items())}}
    print(json.dumps(res, indent=1))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1)


def main():
    p = argparse.ArgumentParser()
    s = p.add_subparsers(dest="cmd", required=True)
    c = s.add_parser("compare"); c.add_argument("a"); c.add_argument("b")
    c.add_argument("--k", type=int, default=32); c.add_argument("--json")
    f = s.add_parser("fullref"); f.add_argument("input"); f.add_argument("text_id"); f.add_argument("out_ref")
    v = s.add_parser("vsfull"); v.add_argument("a"); v.add_argument("text_id"); v.add_argument("out_ref")
    v.add_argument("--k", type=int, default=32); v.add_argument("--json")
    st = s.add_parser("stats"); st.add_argument("out"); st.add_argument("--k", type=int, default=32)
    fu = s.add_parser("full"); fu.add_argument("out"); fu.add_argument("--input-json", default="data/teacher/s/input.json")
    fu.add_argument("--k", type=int, default=32); fu.add_argument("--json")
    a = p.parse_args()
    {"compare": cmd_compare, "fullref": cmd_fullref, "vsfull": cmd_vsfull, "stats": cmd_stats, "full": cmd_full}[a.cmd](a)


if __name__ == "__main__":
    main()
