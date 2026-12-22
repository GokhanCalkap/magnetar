"""Stage 1: Test O and the reader oracle (prereg/phase2_tl_stage1.md).

  stage1.py prep                 items, sequences, placebo map -> runs/tl_stage1/items.json (CPU)
  stage1.py testo                Z, T, P, P-placebo, L on gap items; Z, T, P on both-pass items (GPU, resumable)
  stage1.py testo_f              F (steering) on gap items (GPU, after testo)
  stage1.py train --arm P|Z      reader LoRA on the 144 v2 tasks with P (oracle) or Z loop-entry states (GPU)
  stage1.py evalr --arm P|Z      a reader on the screen items (GPU, resumable)
  stage1.py summary              metrics, intervals, verdicts -> results/phase2_tl_stage1/summary.json (CPU)
Prints only numbers; no text is printed.
"""
import argparse
import collections
import json
import os
import random
import re
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for p in (ROOT, os.path.join(ROOT, "scripts", "table"), os.path.join(ROOT, "scripts", "teacher"),
          os.path.join(ROOT, "scripts", "kgap")):
    sys.path.insert(0, p)
REAL = os.environ.get("BASE_GGUF", os.path.join("models", "base-model.gguf"))
WORK = os.path.join(ROOT, "runs", "tl_stage1")
OUT = os.path.join(ROOT, "results", "phase2_tl_stage1")
V2 = os.path.join(ROOT, "runs", "v2mini")
MAXT = 3500
K = 32
P_SURE = 0.6
NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{2,}$")
MSG_MODEL = "<|message_model|>"
SEED = 20261204
LORA = {"r": 16, "alpha": 32.0}


# ---------------------------------------------------------------------------------------------------------- prep
def cmd_prep(a):
    import glob
    import g0
    import prep
    tok = prep.tokenizer()
    items = {}
    for f in sorted(glob.glob(os.path.join(ROOT, "data", "kgap", "screen", "*.jsonl"))):
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            items[r["id"]] = r
    sc = {(r["id"], r["cond"]): r["pass"] for r in map(json.loads, open(os.path.join(ROOT, "runs", "screen",
                                                                                    "score.jsonl"), encoding="utf-8"))
          if r["sample"] == 0}
    gen = {r["id"]: r for r in map(json.loads, open(os.path.join(ROOT, "runs", "screen", "gen.jsonl"), encoding="utf-8"))
           if r["cond"] == "A" and r["sample"] == 0}
    gap = sorted(i for i in items if sc.get((i, "A")) is False and sc.get((i, "B")) is True)
    both = sorted(i for i in items if sc.get((i, "A")) is True and sc.get((i, "B")) is True)
    leaf = g0.leaf

    def placebo(i):
        t = items[i]
        names = {leaf(x) for x in t["apis"]}
        for same in ("lib", "domain"):
            cands = []
            for j, u in items.items():
                if j == i or u[same] != t[same] or set(u["apis"]) & set(t["apis"]) or any(n in u["docs"] for n in names):
                    continue
                cands.append((abs(len(u["docs"]) - len(t["docs"])), j))
            if cands:
                return min(cands)[1], same
        raise SystemExit(f"no placebo for {i}")
    msg = prep.enc(tok, MSG_MODEL)
    out = []
    for kind, ids in (("gap", gap), ("both", both)):
        for i in ids:
            t = items[i]
            pl, rule = placebo(i)
            text = (msg + prep.enc(tok, gen[i]["content"]))[:MAXT]
            out.append({"id": i, "kind": kind, "domain": t["domain"], "lib": t["lib"], "placebo": pl,
                        "placebo_rule": rule, "text": text,
                        "zp": prep.enc(tok, prep.prefix_text(t["prompt"])),
                        "tp": prep.enc(tok, prep.prefix_text(g0.WRAP.format(docs=t["docs"], prompt=t["prompt"]))),
                        "pp": prep.enc(tok, prep.prefix_text(g0.WRAP.format(docs=items[pl]["docs"], prompt=t["prompt"]))),
                        "verified": t.get("ref", "") + "\n" + t["docs"]})
    os.makedirs(WORK, exist_ok=True)
    json.dump(out, open(os.path.join(WORK, "items.json"), "w"))
    print("gap", len(gap), "both", len(both), "placebo by domain", sum(o["placebo_rule"] == "domain" for o in out),
          "text tokens", sum(len(o["text"]) for o in out), "cut", sum(len(o["text"]) == MAXT for o in out))


# ---------------------------------------------------------------------------------------------------------- model
class Runner:
    def __init__(self, train=False, resident=()):
        from table.qmodel import QModel
        self.q = QModel(REAL, device="cuda", dtype=torch.bfloat16, attn="eager", resident=resident,
                        stream_budget_gb=2.2)
        self.m = self.q.model
        self.tm = self.m.model
        cfg = self.tm.config
        self.core = list(range(cfg.loop_layer_index_start, cfg.loop_layer_index_end))

    def add_lora(self, path=None):
        from table.module import add_reader_lora
        add_reader_lora(self.m, layers=self.core, r=LORA["r"], alpha=LORA["alpha"])
        if path:
            sd = torch.load(path, map_location="cuda")
            res = self.m.load_state_dict(sd, strict=False)
            assert not res.unexpected_keys
        return [p for n, p in self.m.named_parameters() if ".lora_" in n]

    def prelude(self, ids):
        from table.fastfwd import forward_hidden
        with torch.no_grad():
            return forward_hidden(self.tm, torch.tensor([ids]), prelude_only=True)

    def hidden(self, ids, entry=None):
        from table.fastfwd import forward_hidden
        return forward_hidden(self.tm, torch.tensor([ids]), entry_fn=entry)

    def scores(self, h, P, n, text, t_ids=None):
        """answer positions j = 0..n-1 (hidden at P-1+j predicts text[j]): top-32 (if t_ids is None) or log-probs at
        t_ids, top-1 id, log-prob of the text token."""
        out_ids, out_lp, top1, lptext = [], [], [], []
        tt = torch.tensor(text[:n], device=h.device)
        for c in range(0, n, 256):
            hs = h[0, P - 1 + c:P - 1 + min(n, c + 256)]
            lp = self.q.logits(hs).float().log_softmax(-1)
            if t_ids is None:
                top = lp.topk(K, -1)
                out_ids.append(top.indices.int().cpu()); out_lp.append(top.values.cpu())
            else:
                out_lp.append(lp.gather(1, torch.from_numpy(t_ids[c:c + 256]).long().to(lp.device)).cpu())
            top1.append(lp.argmax(-1).int().cpu())
            lptext.append(lp.gather(1, tt[c:c + 256, None])[:, 0].cpu())
        r = {"lp32": torch.cat(out_lp).numpy(), "top1": torch.cat(top1).numpy(), "lptext": torch.cat(lptext).numpy()}
        if t_ids is None:
            r["ids32"] = torch.cat(out_ids).numpy()
        return r


def splice(src_h, src_b, Ps, Pd, n):
    """entry_fn: copy the answer positions' loop-entry state and prelude blocks from the source run."""
    def f(h, blocks):
        h = h.clone()
        h[:, Pd:Pd + n] = src_h[:, Ps:Ps + n]
        nb = []
        for b, sb in zip(blocks, src_b):
            b = b.clone()
            b[:, Pd:Pd + n] = sb[:, Ps:Ps + n]
            nb.append(b)
        return h, nb
    return f


def add_vec(vec, Pd, n):
    def f(h, blocks):
        h = h.clone()
        h[:, Pd:Pd + n] = h[:, Pd:Pd + n] + vec.to(h.dtype)
        return h, blocks
    return f


def load_items():
    return json.load(open(os.path.join(WORK, "items.json")))


def save_npz(path, d):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp.npz"
    np.savez(tmp, **d)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------------------------------------- testo
def cmd_testo(a):
    items = load_items()
    R = Runner(resident=range(6, 18) if a.resident else ())
    t0, ntok = time.time(), 0
    for k, it in enumerate(items):
        path = os.path.join(WORK, "testo", it["id"] + ".npz")
        if os.path.exists(path):
            continue
        text, n = it["text"], len(it["text"])
        zs, ts, ps = it["zp"] + text, it["tp"] + text, it["pp"] + text
        Pz, Pt, Pp = len(it["zp"]), len(it["tp"]), len(it["pp"])
        res = {}
        with torch.no_grad():
            hz, bz = R.prelude(zs)
            ht, bt = R.prelude(ts)
            T = R.scores(R.hidden(ts), Pt, n, text)
            res.update({f"T_{k2}": v for k2, v in T.items()})
            t_ids = T["ids32"]
            for name, seq, P, entry in (("Z", zs, Pz, None), ("P", zs, Pz, splice(ht, bt, Pt, Pz, n))):
                for k2, v in R.scores(R.hidden(seq, entry), P, n, text, t_ids).items():
                    res[f"{name}_{k2}"] = v
            za, ta = hz[0, Pz:Pz + n].float(), ht[0, Pt:Pt + n].float()
            res["dvec"] = (ta - za).mean(0).cpu().numpy()
            res["rel_dh_P"] = np.float32(((ta - za).norm(dim=-1) / za.norm(dim=-1)).mean().item())
            res["hnorm"] = np.float32(za.norm(dim=-1).mean().item())
            ntok += len(zs) * 2 + len(ts)
            if it["kind"] == "gap":
                hp, bp = R.prelude(ps)
                for k2, v in R.scores(R.hidden(zs, splice(hp, bp, Pp, Pz, n)), Pz, n, text, t_ids).items():
                    res[f"PL_{k2}"] = v
                for k2, v in R.scores(R.hidden(ts, splice(hz, bz, Pz, Pt, n)), Pt, n, text, t_ids).items():
                    res[f"L_{k2}"] = v
                ntok += len(zs) + len(ts)
        save_npz(path, res)
        el = time.time() - t0
        print(f"testo {k + 1}/{len(items)} {it['kind']} n={n} {ntok / el:.0f} tok/s elapsed {el / 60:.1f} min", flush=True)
    print("TESTO_DONE")


def cmd_testo_f(a):
    items = [it for it in load_items() if it["kind"] == "gap"]
    dv = {it["id"]: np.load(os.path.join(WORK, "testo", it["id"] + ".npz"))["dvec"] for it in items}
    R = Runner(resident=range(6, 18) if a.resident else ())
    for k, it in enumerate(items):
        path = os.path.join(WORK, "testo_f", it["id"] + ".npz")
        if os.path.exists(path):
            continue
        others = [dv[o["id"]] for o in items if o["domain"] == it["domain"] and o["id"] != it["id"]]
        vec = torch.from_numpy(np.mean(others, 0)).cuda()
        t_ids = np.load(os.path.join(WORK, "testo", it["id"] + ".npz"))["T_ids32"]
        text, n, Pz = it["text"], len(it["text"]), len(it["zp"])
        with torch.no_grad():
            r = R.scores(R.hidden(it["zp"] + text, add_vec(vec, Pz, n)), Pz, n, text, t_ids)
        r = {f"F_{k2}": v for k2, v in r.items()}
        r["rel_dh_F"] = np.float32(vec.norm().item())
        save_npz(path, r)
        print(f"testo_f {k + 1}/{len(items)}", flush=True)
    print("TESTO_F_DONE")


# ---------------------------------------------------------------------------------------------------------- train
def v2_data():
    import check
    stud = {g["id"]: g for g in check.read_input(os.path.join(V2, "student.txt"))}
    teach = {g["id"]: g for g in check.read_input(os.path.join(V2, "teacher_in.txt"))}
    idx, rec = check.load(os.path.join(V2, "target"))
    where = {t: (off, n) for g, t, off, n, _ in idx}
    data = []
    for gid, g in stud.items():
        tid, text = g["texts"][0]
        t2, text2 = teach[gid]["texts"][0]
        assert text == text2 and tid in where and where[tid][1] == len(text)
        off, n = where[tid]
        r = rec[off:off + n]
        data.append({"id": gid, "zp": g["prefix"], "tp": teach[gid]["prefix"], "text": text,
                     "t_ids": np.ascontiguousarray(r[:, 1:1 + K].view(np.int32)), "t_lps": np.ascontiguousarray(r[:, 1 + K:])})
    return data


def cmd_pre_teacher(a):
    """the teacher loop-entry states at the answer positions of the 144 v2 texts, one fresh process (teacher
    sequences reach 7.1K tokens; inside the training process they did not fit beside its state)"""
    data = v2_data()
    R = Runner()
    d_out = os.path.join(WORK, "tprelude")
    os.makedirs(d_out, exist_ok=True)
    for k, d in enumerate(sorted(data, key=lambda x: -(len(x["tp"]) + len(x["text"])))):
        path = os.path.join(d_out, d["id"].replace("/", "_") + ".pt")
        if os.path.exists(path):
            continue
        torch.cuda.empty_cache()
        ht, bt = R.prelude(d["tp"] + d["text"])
        assert len(bt) == 1
        Pt, n = len(d["tp"]), len(d["text"])
        torch.save(ht[0, Pt:Pt + n].cpu().clone(), path + ".tmp")
        os.replace(path + ".tmp", path)
        if k % 20 == 0:
            print(f"pre_teacher {k + 1}/{len(data)}", flush=True)
    print("PRE_TEACHER_DONE")


def train_batches(data, ep, budget=4096):
    """length-bucketed batches under a padded-token budget (as train_s.py), shuffled per epoch"""
    idx = sorted(range(len(data)), key=lambda i: len(data[i]["zp"]) + len(data[i]["text"]))
    out, cur = [], []
    for i in idx:
        L = len(data[i]["zp"]) + len(data[i]["text"])
        if cur and max(L, max(len(data[j]["zp"]) + len(data[j]["text"]) for j in cur)) * (len(cur) + 1) > budget:
            out.append(cur); cur = []
        cur.append(i)
    if cur:
        out.append(cur)
    random.Random(f"{SEED}:{ep}").shuffle(out)
    return out


def cmd_train(a):
    """One padded batch per step (right padding; causal attention keeps the real positions exact). For arm P the
    teacher prelude runs per text without autograd and its answer-position states are spliced into each row."""
    import train_s
    from table.fastfwd import forward_hidden
    data = v2_data()
    torch.manual_seed(SEED)
    R = Runner()
    params = R.add_lora()
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=0.0)
    R.m.train()
    out = os.path.join(WORK, f"reader_{a.arm}")
    os.makedirs(out, exist_ok=True)
    log = open(os.path.join(out, "log.jsonl"), "w")
    step, t0, ntok = 0, time.time(), 0
    for ep in range(2):
        for b in train_batches(data, ep):
            rows = [data[i] for i in b]
            L = max(len(d["zp"]) + len(d["text"]) for d in rows)
            ids = torch.zeros((len(rows), L), dtype=torch.long)
            for r, d in enumerate(rows):
                seq = d["zp"] + d["text"]
                ids[r, :len(seq)] = torch.tensor(seq)
            entry = None
            if a.arm == "P":
                # teacher loop-entry states precomputed by pre_teacher (the prelude's only block state is the token
                # embedding, equal in both sequences at the answer tokens, so only the hidden state is spliced)
                src = [torch.load(os.path.join(WORK, "tprelude", d["id"].replace("/", "_") + ".pt")).cuda()
                       for d in rows]

                def entry(h, blocks, rows=rows, src=src):
                    assert len(blocks) == 1
                    h = h.clone()
                    for r, d in enumerate(rows):
                        Pz, n = len(d["zp"]), len(d["text"])
                        h[r, Pz:Pz + n] = src[r]
                    return h, blocks
            h = forward_hidden(R.tm, ids, entry_fn=entry)
            hsel = torch.cat([h[r, len(d["zp"]) - 1:len(d["zp"]) - 1 + len(d["text"])] for r, d in enumerate(rows)])
            t_ids = torch.from_numpy(np.concatenate([d["t_ids"] for d in rows])).long().cuda()
            t_lps = torch.from_numpy(np.concatenate([d["t_lps"] for d in rows])).cuda()
            n_tot = hsel.shape[0]
            tot = train_s.loss_fn(R.q, hsel, t_ids, t_lps)
            (tot[0] / n_tot).backward()
            opt.step(); opt.zero_grad(set_to_none=True)
            step += 1
            ntok += int(ids.numel())
            el = time.time() - t0
            log.write(json.dumps({"step": step, "epoch": ep, "ce": float(tot[0]) / n_tot, "kl": float(tot[1]) / n_tot,
                                  "texts": len(rows), "tok_s": round(ntok / el, 1)}) + "\n"); log.flush()
            if step % 10 == 0:
                print(f"train {a.arm} step {step} ep {ep} kl {float(tot[1]) / n_tot:.4f} {ntok / el:.0f} tok/s "
                      f"{el / 60:.1f} min", flush=True)
            if a.max_steps and step >= a.max_steps:
                print("max steps reached (test)"); return
        sd = {k: v for k, v in R.m.state_dict().items() if ".lora_" in k}
        torch.save(sd, os.path.join(out, f"lora_ep{ep}.pt"))
    torch.save(sd, os.path.join(out, "lora.pt"))
    print(f"TRAIN_{a.arm}_DONE")


# ---------------------------------------------------------------------------------------------------------- evalr
def cmd_evalr(a):
    items = load_items()
    jobs = [("RP", "P"), ("RP", "Z"), ("RP", "PL"), ("RZ", "Z")]
    for arm in ("R" + a.arm,):                        # one process per reader (pinned host memory, Windows)
        R = Runner()
        R.add_lora(os.path.join(WORK, f"reader_{arm[1]}", "lora.pt"))
        R.m.eval()
        for k, it in enumerate(items):
            for (ja, cond) in jobs:
                if ja != arm or (it["kind"] == "both" and cond not in ("P", "Z")) or \
                        (it["kind"] == "both" and arm == "RP" and cond == "Z"):
                    continue
                path = os.path.join(WORK, "evalr", f"{arm}_{cond}", it["id"] + ".npz")
                if os.path.exists(path):
                    continue
                t_ids = np.load(os.path.join(WORK, "testo", it["id"] + ".npz"))["T_ids32"]
                text, n, Pz = it["text"], len(it["text"]), len(it["zp"])
                zs = it["zp"] + text
                torch.cuda.empty_cache()
                with torch.no_grad():
                    entry = None
                    if cond == "P":
                        ht, bt = R.prelude(it["tp"] + text)
                        entry = splice(ht, bt, len(it["tp"]), Pz, n)
                    elif cond == "PL":
                        hp, bp = R.prelude(it["pp"] + text)
                        entry = splice(hp, bp, len(it["pp"]), Pz, n)
                    r = R.scores(R.hidden(zs, entry), Pz, n, text, t_ids)
                save_npz(path, r)
            print(f"evalr {arm} {k + 1}/{len(items)}", flush=True)
    print(f"EVALR_{a.arm}_DONE")


# ---------------------------------------------------------------------------------------------------------- summary
def cmd_summary(a):
    import prep
    tok = prep.tokenizer()
    items = load_items()
    if a.partial:                                     # code check on finished items only (no decision on it)
        items = [it for it in items if os.path.exists(os.path.join(WORK, "testo", it["id"] + ".npz"))]
    piece = {}

    def name_ok(t, verified):
        if t not in piece:
            piece[t] = tok.decode([int(t)]).strip()
        s = piece[t]
        return bool(NAME.match(s)) and s in verified

    per = collections.defaultdict(dict)       # cond -> item -> (num, den, flips, n_gap, kl_sum, n_ng)
    harm = collections.defaultdict(dict)
    rel = {"P": [], "F": []}
    for it in items:
        d = dict(np.load(os.path.join(WORK, "testo", it["id"] + ".npz")))
        conds = {"T": None, "Z": None, "P": None}
        if it["kind"] == "gap":
            conds.update({"PL": None, "L": None})
            fp = os.path.join(WORK, "testo_f", it["id"] + ".npz")
            if os.path.exists(fp):
                d.update(dict(np.load(fp)))
                conds["F"] = None
                rel["F"].append(float(d["rel_dh_F"]) / float(d["hnorm"]))
        rel["P"].append(float(d["rel_dh_P"]))
        arr = {c: {"lp32": d[f"{c}_lp32"], "top1": d[f"{c}_top1"], "lptext": d[f"{c}_lptext"]} for c in conds}
        for name in ("RP_P", "RP_Z", "RP_PL", "RZ_Z"):
            fp = os.path.join(WORK, "evalr", name, it["id"] + ".npz")
            if os.path.exists(fp):
                e = np.load(fp)
                arr[name] = {"lp32": e["lp32"], "top1": e["top1"], "lptext": e["lptext"]}
        t_ids, t_lp = d["T_ids32"], d["T_lp32"]
        lt = t_lp - np.logaddexp.reduce(t_lp, axis=1, keepdims=True)
        pt = np.exp(lt)
        y = t_ids[:, 0]
        sure = np.exp(t_lp[:, 0]) >= P_SURE
        gapm = sure & (y != arr["Z"]["top1"]) & np.array([name_ok(t, it["verified"]) for t in y])
        if it["kind"] == "gap":
            lz, lT = arr["Z"]["lp32"][:, 0], arr["T"]["lp32"][:, 0]
            for c, x in arr.items():
                lx = x["lp32"][:, 0]
                kl = (pt * (lt - x["lp32"])).sum(1)
                per[c][it["id"]] = (float((lx - lz)[gapm].sum()), float((lT - lz)[gapm].sum()),
                                    int((x["top1"] == y)[gapm].sum()), int(gapm.sum()), float(kl[~gapm].sum()),
                                    int((~gapm).sum()))
        else:
            for c, x in arr.items():
                harm[c][it["id"]] = float((x["lptext"] - arr["Z"]["lptext"]).mean())
    gap_ids = sorted(next(iter(per.values())).keys())
    rng = np.random.default_rng(SEED)
    B = [rng.integers(0, len(gap_ids), len(gap_ids)) for _ in range(2000)]

    def G(c, idx=None):
        ids = gap_ids if idx is None else [gap_ids[i] for i in idx]
        num = sum(per[c][i][0] for i in ids); den = sum(per[c][i][1] for i in ids)
        return num / den if den else float("nan")

    def ci(fn):
        v = np.array([fn(b) for b in B]); return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    res = {"prereg": "prereg/phase2_tl_stage1.md", "n_gap_items": len(gap_ids),
           "n_gap_positions": sum(per["Z"][i][3] for i in gap_ids),
           "items_with_gap_positions": sum(per["Z"][i][3] > 0 for i in gap_ids), "conds": {}}
    for c in per:
        if any(i not in per[c] for i in gap_ids):
            continue
        ng = sum(per[c][i][3] for i in gap_ids); nn = sum(per[c][i][5] for i in gap_ids)
        res["conds"][c] = {"G": G(c), "G_ci": ci(lambda b, c=c: G(c, b)),
                           "flip": sum(per[c][i][2] for i in gap_ids) / ng,
                           "nongap_kl_T": sum(per[c][i][4] for i in gap_ids) / nn,
                           "harm_bothpass": float(np.mean(list(harm[c].values()))) if c in harm and harm[c] else None}
    res["rel_dh"] = {k: float(np.mean(v)) if v else None for k, v in rel.items()}
    cs = res["conds"]
    if "RP_P" in cs and "RZ_Z" in cs:
        diff = G("RP_P") - G("RZ_Z")
        dci = ci(lambda b: G("RP_P", b) - G("RZ_Z", b))
        pl_gain = G("RP_PL") - G("RZ_Z") if "RP_PL" in cs else float("nan")
        res["stage1"] = {"G_RP_P_minus_RZ": diff, "ci": dci, "placebo_gain_over_RZ": pl_gain,
                         "nongap_kl_RP_P": cs["RP_P"]["nongap_kl_T"], "nongap_kl_Z": cs["Z"]["nongap_kl_T"]}
        ok = diff >= 0.15 and dci[0] > 0 and pl_gain < 0.5 * diff and cs["RP_P"]["nongap_kl_T"] <= cs["Z"]["nongap_kl_T"]
        res["stage1"]["verdict"] = "pass" if ok else ("kill" if diff <= 0.05 else "between")
    gp = cs["P"]["G"]
    tv = "strong" if gp >= 0.40 else ("partial" if gp >= 0.15 else "closed")
    if gp > 0 and (cs.get("PL", {}).get("G", 0) >= 0.5 * gp or cs.get("F", {}).get("G", 0) >= 0.5 * gp):
        tv = "closed (controls explain half or more)"
    res["testo_verdict"] = tv
    if a.partial:
        print("partial check ok:", len(gap_ids), "gap items,", res["n_gap_positions"], "gap positions,",
              sorted(res["conds"]))
        return
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "testo", "testo_f", "pre_teacher", "train", "evalr", "summary"])
    ap.add_argument("--arm", choices=["P", "Z"])
    ap.add_argument("--max-steps", type=int, default=0, help="train: stop after this many steps (speed test)")
    ap.add_argument("--partial", action="store_true", help="summary: code check on the items finished so far")
    ap.add_argument("--resident", action="store_true", help="keep the loop core's experts on the GPU (forward only)")
    a = ap.parse_args()
    globals()["cmd_" + a.cmd](a)


if __name__ == "__main__":
    main()
