"""Stage 0, part 1 (prereg/phase2_tl_stage0.md): key recurrence.

For gap positions of new tasks (P1: the v2 gap positions; P2: name positions in the screen's passing docs answers),
measure whether the (key, correct next token) pair occurs in *other* training tasks, for several key families.
Prints and saves only aggregate numbers; no text is printed.

  .venv-table/Scripts/python.exe scripts/table/s0_recurrence.py [--boot 2000]
  -> results/phase2_tl_stage0/recurrence.json
"""
import argparse
import collections
import json
import os
import random
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts", "teacher"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "table"))
import prep  # noqa: E402
import check  # noqa: E402

V2 = os.path.join(ROOT, "runs", "v2mini")
OUT = os.path.join(ROOT, "results", "phase2_tl_stage0")
K, P_SURE = 32, 0.6
NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{2,}$")
CHAIN = re.compile(r"^[A-Za-z0-9_.:]+$")
KP_CAP = 12
SCREEN_LIB_TO_AREA = {"postgres": "postgres", "polars": "polars", "redis": "redis", "open3d": "open3d", "rust": "rust",
                      "yara": "yara-x", "httpx": "httpx", "mcp-py": "mcp-py", "pe": "pe", "blender-gn": "blender"}
BASE_FAMS = ["K1", "K0-2", "K0-3", "K0-4", "KP"]
LIB_FAMS = ["K0-2-lib", "K0-3-lib", "K0-4-lib", "KP-lib"]
FAMS = BASE_FAMS + LIB_FAMS
UNIONS = {"K0": ["K0-4", "K0-3", "K0-2"], "K-mix": ["KP", "K0-3", "K0-2"], "K0-lib": ["K0-4-lib", "K0-3-lib", "K0-2-lib"],
          "K-mix-lib": ["KP-lib", "K0-3-lib", "K0-2-lib"]}


class Keyer:
    def __init__(self, tok):
        h = json.load(open(os.path.join(ROOT, "runs", "s_train", "table", "ckpt_best", "hasher.json")))
        self.map = np.asarray(h["token_map"], dtype=np.int64)
        self.tok = tok
        self._raw = {}
        self.areas = {}

    def raw(self, i):
        if i not in self._raw:
            self._raw[i] = self.tok.decode([int(i)])
        return self._raw[i]

    def is_chain(self, i):
        s = self.raw(i).lstrip()
        return bool(s) and bool(CHAIN.match(s))

    def kp(self, ids, c, p):
        """Name-path key at input position p (ids: raw token ids, c: mapped ids)."""
        j = p
        tail = ()
        if not self.is_chain(ids[j]):
            tail = (c[j],)
            j -= 1
        chain = []
        while j >= 0 and len(chain) + len(tail) < KP_CAP and self.is_chain(ids[j]):
            chain.append(c[j])
            if self.raw(ids[j])[:1].isspace():
                break
            j -= 1
        if not chain:
            return None
        return hash(("KP",) + tuple(reversed(chain)) + tail)

    def keys(self, ids, area, positions):
        """Keys for each input position in `positions` -> {fam: [key or None]}."""
        c = self.map[np.asarray(ids, dtype=np.int64)].tolist()
        a = self.areas.setdefault(area, len(self.areas))
        out = {f: [] for f in FAMS}
        for p in positions:
            out["K1"].append(hash(("K1", c[p])))
            for n in (2, 3, 4):
                k = hash((f"K0-{n}",) + tuple(c[p - n + 1:p + 1])) if p - n + 1 >= 0 else None
                out[f"K0-{n}"].append(k)
                out[f"K0-{n}-lib"].append(None if k is None else hash((a, k)))
            k = self.kp(ids, c, p)
            out["KP"].append(k)
            out["KP-lib"].append(None if k is None else hash((a, k)))
        return out


def load_rows():
    by = collections.OrderedDict()
    for r in prep.load_rows():
        by.setdefault(r["task_id"], []).append(r)
    return by


def ref_entries(keyer, tok, rows):
    """Per task: list of (fam_keys, next_tokens) over its verified texts."""
    ent = {}
    for n_done, (tid, rs) in enumerate(rows.items()):
        lst = []
        for r in rs:
            ids = prep.enc(tok, r["text"])
            if len(ids) < 2:
                continue
            pos = list(range(len(ids) - 1))
            lst.append((keyer.keys(ids, r["area"], pos), ids[1:]))
        ent[tid] = lst
        if n_done % 200 == 0:
            print("ref", n_done, "/", len(rows), flush=True)
    return ent


def count(entries_iter, fam):
    d = {}
    for keys, nxt in entries_iter:
        for k, y in zip(keys[fam], nxt):
            if k is None:
                continue
            dk = d.get(k)
            if dk is None:
                d[k] = {y: 1}
            else:
                dk[y] = dk.get(y, 0) + 1
    return d


def judge(dist, own, y):
    """(occurs, rec, maj, conf) for one probe; dist/own: next-token counts of the key in the reference / own task."""
    if dist is None:
        return 0, 0, 0, None, 0
    eff = {t: c - (own.get(t, 0) if own else 0) for t, c in dist.items()}
    eff = {t: c for t, c in eff.items() if c > 0}
    tot = sum(eff.values())
    if tot == 0:
        return 0, 0, 0, None, 0
    cy = eff.get(y, 0)
    top5 = int(cy > 0 and sum(1 for c in eff.values() if c > cy) < 5)    # exploratory (post hoc): y among the top 5
    return 1, int(cy > 0), int(cy > 0 and cy == max(eff.values())), 1.0 - cy / tot, top5


def p1_probes(keyer, tok, rows):
    wt, rt = load_rec(f"{V2}/teacher")
    wb, rb = load_rec(f"{V2}/base")
    groups = {g["id"]: g for g in check.read_input(f"{V2}/student.txt")}
    probes = []   # (task, area, {fam: key}, y)
    for tid_text, (ot, n) in wt.items():
        ob, nb = wb[tid_text]
        tid = tid_text.split("#")[0]
        g = groups[tid]
        text = dict(g["texts"])[tid_text]
        assert len(text) == n, tid_text
        verified = "\n".join(r["text"] for r in rows[tid])
        T, B = rt[ot:ot + n], rb[ob:ob + n]
        t_ids, b_ids = T[:, 1:1 + K].view(np.int32), B[:, 1:1 + K].view(np.int32)
        t_lp = T[:, 1 + K:]
        lt = t_lp - np.logaddexp.reduce(t_lp, axis=1, keepdims=True)
        sel = np.nonzero((np.exp(lt[:, 0]) >= P_SURE) & (t_ids[:, 0] != b_ids[:, 0]))[0]
        seq = list(g["prefix"]) + list(text)
        P = len(g["prefix"])
        area = rows[tid][0]["area"]
        for j in sel:
            y = int(t_ids[j, 0])
            s = tok.decode([y]).strip()
            if not (NAME.match(s) and s in verified):
                continue
            p = P + int(j) - 1          # input position whose output predicts text token j
            ks = keyer.keys(seq, area, [p])
            probes.append((tid, area, {f: ks[f][0] for f in FAMS}, y))
    return probes


def load_rec(prefix):
    idx, raw = check.load(prefix)
    return {t: (off, n) for g, t, off, n, _ in idx}, raw


def p2_probes(keyer, tok):
    gen = [json.loads(line) for line in open(os.path.join(ROOT, "runs", "screen", "gen.jsonl"), encoding="utf-8")]
    sc = {(r["id"], r["cond"], r["sample"]): r["pass"]
          for r in (json.loads(line) for line in open(os.path.join(ROOT, "runs", "screen", "score.jsonl"), encoding="utf-8"))}
    probes = []
    for r in gen:
        if r["cond"] != "B" or r["sample"] != 0 or r["lib"] not in SCREEN_LIB_TO_AREA or not sc.get((r["id"], "B", 0)):
            continue
        area = SCREEN_LIB_TO_AREA[r["lib"]]
        ids = prep.enc(tok, r["content"])
        pos = [p for p in range(len(ids) - 1) if NAME.match(tok.decode([ids[p + 1]]).strip())]
        if not pos:
            continue
        ks = keyer.keys(ids, area, pos)
        for i, p in enumerate(pos):
            probes.append(("screen:" + r["id"], area, {f: ks[f][i] for f in FAMS}, ids[p + 1]))
    return probes


def evaluate(probes, counts_by_fam, own_by_task_fam):
    """Per probe and family: (defined, occurs, rec, maj, conf)."""
    res = {f: [] for f in FAMS}
    for tid, area, ks, y in probes:
        for f in FAMS:
            k = ks[f]
            if k is None:
                res[f].append((0, 0, 0, 0, None, 0))
                continue
            own = own_by_task_fam.get(tid, {}).get(f, {}).get(k) if own_by_task_fam else None
            o, rc, mj, cf, t5 = judge(counts_by_fam[f].get(k), own, y)
            res[f].append((1, o, rc, mj, cf, t5))
    return res


def summarise(probes, res, boot=0, seed=0):
    n = len(probes)
    out = {"n_positions": n, "n_tasks": len({p[0] for p in probes})}
    fams = {}
    for f in FAMS:
        r = res[f]
        occ = [x for x in r if x[1]]
        fams[f] = {"cov": sum(x[0] for x in r) / n, "rec": sum(x[2] for x in r) / n, "maj": sum(x[3] for x in r) / n,
                   "conf": (sum(x[4] for x in occ) / len(occ)) if occ else None, "occurs": len(occ) / n,
                   "top5_posthoc": sum(x[5] for x in r) / n}
    for u, members in UNIONS.items():
        rec = maj_any = maj_spec = 0
        confs = []
        for i in range(n):
            rs = [res[m][i] for m in members]
            rec += any(x[2] for x in rs)
            maj_any += any(x[3] for x in rs)
            first = next((x for x in rs if x[1]), None)       # most specific member whose key occurs
            if first is not None:
                maj_spec += first[3]
                confs.append(first[4])
        t5 = sum(any(res[m][i][5] for m in members) for i in range(n))
        fams[u] = {"top5_any_posthoc": t5 / n, "rec": rec / n, "maj_any": maj_any / n, "maj_specific": maj_spec / n,
                   "conf_specific": (sum(confs) / len(confs)) if confs else None}
    out["families"] = fams
    if boot:
        tasks = sorted({p[0] for p in probes})
        idx = collections.defaultdict(list)
        for i, p in enumerate(probes):
            idx[p[0]].append(i)
        rng = np.random.default_rng(seed)
        cis = {}
        for f in ["K0-2", "K0-3", "K0-4", "KP", "K0", "K-mix", "KP-lib", "K-mix-lib"]:
            if f in UNIONS:
                per = []
                for i in range(n):
                    rs = [res[m][i] for m in UNIONS[f]]
                    first = next((x for x in rs if x[1]), None)
                    per.append((int(any(x[2] for x in rs)), first[3] if first else 0))
            else:
                per = [(x[2], x[3]) for x in res[f]]
            per = np.asarray(per, dtype=float)
            sums = np.asarray([per[idx[t]].sum(0) for t in tasks])
            cnt = np.asarray([len(idx[t]) for t in tasks], dtype=float)
            bs = []
            for _ in range(boot):
                s = rng.integers(0, len(tasks), len(tasks))
                bs.append(sums[s].sum(0) / cnt[s].sum())
            bs = np.asarray(bs)
            cis[f] = {"rec": [float(np.percentile(bs[:, 0], 2.5)), float(np.percentile(bs[:, 0], 97.5))],
                      "maj": [float(np.percentile(bs[:, 1], 2.5)), float(np.percentile(bs[:, 1], 97.5))]}
        out["ci95_by_task"] = cis
    by_area = collections.defaultdict(lambda: [0, 0, 0])
    for i, p in enumerate(probes):
        b = by_area[p[1]]
        b[0] += 1
        b[1] += res["KP"][i][2]
        b[2] += any(res[m][i][2] for m in UNIONS["K-mix"])
    out["by_area_rec"] = {a: {"n": v[0], "KP": v[1] / v[0], "K-mix": v[2] / v[0]} for a, v in sorted(by_area.items())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--out-name", default="recurrence.json")
    a = ap.parse_args()
    tok = prep.tokenizer()
    keyer = Keyer(tok)
    rows = load_rows()
    v2_tasks = json.load(open(f"{V2}/tasks.json"))["tasks"]
    print("tasks", len(rows), "v2", len(v2_tasks), flush=True)
    ent = ref_entries(keyer, tok, rows)

    by_area = collections.defaultdict(list)
    for tid, rs in rows.items():
        by_area[rs[0]["area"]].append(tid)
    rng = random.Random(20261204)
    v2set = set(v2_tasks)
    subsets = {}
    for n in (12, 25, 50, "all"):
        pick = []
        for area, ids in sorted(by_area.items()):
            base = [t for t in ids if t in v2set]
            rest = sorted(t for t in ids if t not in v2set)
            rng2 = random.Random(f"{20261204}:{area}")
            rng2.shuffle(rest)
            extra = rest if n == "all" else rest[:max(0, n - len(base))]
            pick += base + extra
        subsets[str(n)] = pick

    print("probes P1", flush=True)
    p1 = p1_probes(keyer, tok, rows)
    print("P1 positions", len(p1), flush=True)
    print("probes P2", flush=True)
    p2 = p2_probes(keyer, tok)
    print("P2 positions", len(p2), flush=True)

    own = {}
    for tid in {p[0] for p in p1}:
        own[tid] = {f: count(ent[tid], f) for f in FAMS}

    result = {"prereg": "prereg/phase2_tl_stage0.md", "P1": {}, "P2": {}, "subset_sizes": {k: len(v) for k, v in subsets.items()}}
    for n, pick in subsets.items():
        counts = {}
        for f in FAMS:
            counts[f] = count((e for t in pick for e in ent[t]), f)
        result["P1"][f"R-text({n})"] = summarise(p1, evaluate(p1, counts, own), boot=a.boot if n == "all" else 0)
        result["P2"][f"R-text({n})"] = summarise(p2, evaluate(p2, counts, None), boot=a.boot if n == "all" else 0)
        print("done subset", n, flush=True)

    # R-gap: the other v2 tasks' gap positions (strict on-policy reference at 12 tasks per area)
    gcounts = {f: {} for f in FAMS}
    gown = collections.defaultdict(lambda: {f: {} for f in FAMS})
    for tid, area, ks, y in p1:
        for f in FAMS:
            k = ks[f]
            if k is None:
                continue
            for d in (gcounts[f], gown[tid][f]):
                dk = d.setdefault(k, {})
                dk[y] = dk.get(y, 0) + 1
    result["P1"]["R-gap"] = summarise(p1, evaluate(p1, gcounts, gown))

    os.makedirs(OUT, exist_ok=True)
    json.dump(result, open(os.path.join(OUT, a.out_name), "w"), indent=1)

    def line(tag, s):
        fm = s["families"]
        cells = []
        for f in ["K1", "K0-2", "K0-3", "K0-4", "KP", "KP-lib"]:
            cells.append(f"{f} {fm[f]['rec']*100:5.1f}/{fm[f]['maj']*100:5.1f}")
        for u in ["K0", "K-mix", "K-mix-lib"]:
            cells.append(f"{u} {fm[u]['rec']*100:5.1f}/{fm[u]['maj_specific']*100:5.1f}")
        print(f"{tag:22s} " + " | ".join(cells))
    print("rec/maj in % (unions: rec / maj_specific)")
    for p in ("P1", "P2"):
        for ref, s in result[p].items():
            line(f"{p} {ref}", s)
    print("saved", os.path.join(OUT, a.out_name))


if __name__ == "__main__":
    main()
