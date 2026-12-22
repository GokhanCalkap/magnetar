"""Train the S table (and/or a reader LoRA) on the frozen phase-1 model by privileged self-distillation.

Prereg: prereg/phase2_s_train.md. The student is our GGUF model
(table/qmodel.py, weights as shipped) reading the S texts WITHOUT the docs (data/teacher/s/student.txt, from
scripts/teacher/prep.py student); the target at every text token is the teacher's top-32 distribution computed by
llama.cpp with the docs in context (data/teacher/s/teacher_s.*, tools/teachercap/teachercap.cpp). Loss per target
position: cross-entropy of the student's full-vocabulary log-softmax against the teacher's top-32 probabilities
renormalised to 1 (= KL to that distribution plus a constant).

Arms: --arm table (rows + read head at the loop entry, layer 5), lora (reader LoRA alone: rank 8 on attention of
layers 6-11), table_lora (both).

Joint training options (prereg/phase2_tl_stage0.md part 2):
  --base PREFIX --table-dropout P   for a share P of the training texts the table is switched off and the target is
                                    the base model's own distribution (records PREFIX.*, same text ids as --teacher):
                                    the LoRA must then change nothing, so knowledge has to pass through the table
  --anchor-student F --anchor-target PREFIX --anchor-share S   general texts with the base target, table on, mixed in
                                    at share S of the training texts per epoch
  --allowed-rows FILE.npy           bool mask over rows: the others are exactly zero and never updated
  --kp-heads N, --ngram-max, --ngram-heads   K-path (name-path) key heads next to the n-gram heads (table/hasher.py)
  --lora-layers core                the loop core (layers loop_layer_index_start .. end-1; 6-17 on the real model)

usage (repository root, .venv-table python, GPU; the llama-server must be stopped):
  train_s.py --arm table --out runs/s_train/table [--epochs 2] [--tokens-per-step 4096] [--resume]
Writes OUT/log.jsonl (one line per step and per validation), OUT/ckpt/ (table and/or LoRA, optimiser state, step),
OUT/split.json (validation groups).
"""
import argparse
import hashlib
import json
import math
import os
import random
import sys
import time

import numpy as np

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
import torch  # noqa: E402
from torch.utils.checkpoint import checkpoint

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "table"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "teacher"))

REAL = os.environ.get("BASE_GGUF", os.path.join("models", "base-model.gguf"))
K = 32
PAD = 0


def read_groups(path):
    import check
    return check.read_input(path)


def is_val(gid: str, frac: float) -> bool:
    h = int(hashlib.sha256(gid.encode()).hexdigest()[:8], 16)
    return h < frac * 2 ** 32


class Data:
    def __init__(self, student_txt, teacher_prefix, input_json, val_frac, base_prefix=None):
        import check
        self.groups = read_groups(student_txt)
        idx, self.rec = check.load(teacher_prefix)
        self.where = {t: (off, n) for g, t, off, n, _ in idx}
        self.base_rec = self.base_where = None
        if base_prefix:
            bidx, self.base_rec = check.load(base_prefix)
            self.base_where = {t: (off, n) for g, t, off, n, _ in bidx}
        meta = json.load(open(input_json)) if input_json else {"groups": []}
        self.domain = {g["id"]: g["domain"] for g in meta["groups"]}
        self.train, self.val = [], []
        for g in self.groups:
            for tid, toks in g["texts"]:
                if tid not in self.where:
                    continue
                off, n = self.where[tid]
                assert n == len(toks), tid
                if self.base_where is not None:
                    assert self.base_where[tid][1] == n, tid
                item = (g["id"], tid, g["prefix"], toks, off, self)
                (self.val if is_val(g["id"], val_frac) else self.train).append(item)

    def batches(self, items, tokens_per_step, seed):
        """length-bucketed batches under a token budget (padded length x batch size)"""
        rng = random.Random(seed)
        items = sorted(items, key=lambda x: len(x[2]) + len(x[3]))
        out, cur = [], []
        for it in items:
            L = len(it[2]) + len(it[3])
            if cur and max(L, max(len(c[2]) + len(c[3]) for c in cur)) * (len(cur) + 1) > tokens_per_step:
                out.append(cur); cur = []
            cur.append(it)
        if cur:
            out.append(cur)
        rng.shuffle(out)
        return out

    def targets(self, item, base=False):
        _, tid, _, toks, off, _ = item
        if base:
            off = self.base_where[tid][0]
            r = self.base_rec[off:off + len(toks)]
        else:
            r = self.rec[off:off + len(toks)]
        ids = r[:, 1:1 + K].view(np.int32)
        lps = r[:, 1 + K:]
        return ids, lps


def make_batch(data, batch, device, use_base=None):
    """use_base: per item, take the target from the item's base records (table dropout) instead of its targets."""
    L = max(len(it[2]) + len(it[3]) for it in batch)
    ids = torch.full((len(batch), L), PAD, dtype=torch.long)
    pos_b, pos_s, t_ids, t_lps = [], [], [], []
    for b, it in enumerate(batch):
        _, _, p, t, _, src = it
        seq = p + t
        ids[b, :len(seq)] = torch.tensor(seq)
        P = len(p)
        pos_b += [b] * len(t)
        pos_s += list(range(P - 1, P - 1 + len(t)))
        i, l = src.targets(it, base=bool(use_base[b]) if use_base is not None else False)
        t_ids.append(torch.from_numpy(np.ascontiguousarray(i)).long())
        t_lps.append(torch.from_numpy(np.ascontiguousarray(l)))
    return (ids, torch.tensor(pos_b), torch.tensor(pos_s), torch.cat(t_ids).to(device), torch.cat(t_lps).to(device))


def chunk_loss(q, h, t_ids, t_lps):
    """sum over rows of CE(student, renormalised teacher top-K) and of KL; logits never kept (checkpointed)."""
    lg = q.logits(h)                                       # [n, V] fp32
    lse = lg.logsumexp(-1, keepdim=True)
    ls = lg.gather(1, t_ids) - lse                         # student log-probs on the teacher's ids
    lt = t_lps - torch.logsumexp(t_lps, -1, keepdim=True)  # renormalised teacher log-probs
    pt = lt.exp()
    ce = -(pt * ls).sum(-1)
    kl = (pt * (lt - ls)).sum(-1)
    return torch.stack([ce.sum(), kl.sum()])


def loss_fn(q, hsel, t_ids, t_lps, rows_per_chunk=512, grad=True):
    tot = torch.zeros(2, device=hsel.device)
    for a in range(0, hsel.shape[0], rows_per_chunk):
        b = min(hsel.shape[0], a + rows_per_chunk)
        if grad:
            tot = tot + checkpoint(chunk_loss, q, hsel[a:b], t_ids[a:b], t_lps[a:b], use_reentrant=False)
        else:
            tot = tot + chunk_loss(q, hsel[a:b], t_ids[a:b], t_lps[a:b])
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["table", "lora", "table_lora"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--tokens-per-step", type=int, default=4096)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--row-lr", type=float, default=0.03)
    ap.add_argument("--lora-lr", type=float, default=2e-4)
    ap.add_argument("--rows-per-head", type=int, default=2 ** 20)
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--val-every", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--patience", type=int, default=2,
                    help="after the first epoch: stop when this many validations in a row gave no new best by at "
                         "least --min-gain (prereg phase2_s_train Amendment 2); 0 = never")
    ap.add_argument("--min-gain", type=float, default=0.002, help="relative validation-KL gain that counts as better")
    ap.add_argument("--worse-stop", type=float, default=0.01,
                    help="after the first epoch: stop at once when validation KL is this much (relative) above the best")
    ap.add_argument("--seed", type=int, default=20261203)
    ap.add_argument("--student", default=os.path.join(ROOT, "data", "teacher", "s", "student.txt"))
    ap.add_argument("--teacher", default=os.path.join(ROOT, "data", "teacher", "s", "teacher_s"))
    ap.add_argument("--input-json", default=os.path.join(ROOT, "data", "teacher", "s", "input.json"))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--model", default=REAL)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--layer", type=int, default=5)
    ap.add_argument("--keys", choices=["ngram", "unigram"], default="ngram",
                    help="unigram: control table whose columns hash the current token only")
    ap.add_argument("--lora-layers", default="6-11", help="first-last layer of the LoRA (inclusive)")
    ap.add_argument("--lora-rank", type=int, default=8)
    ap.add_argument("--lora-alpha", type=float, default=16.0)
    ap.add_argument("--base", help="base-model records of the training texts (needed for --table-dropout)")
    ap.add_argument("--table-dropout", type=float, default=0.0)
    ap.add_argument("--anchor-student"); ap.add_argument("--anchor-target"); ap.add_argument("--anchor-share", type=float, default=0.0)
    ap.add_argument("--allowed-rows", help=".npy bool mask over the table's rows")
    ap.add_argument("--kp-heads", type=int, default=0)
    ap.add_argument("--kp-rows-per-head", type=int, default=0)
    ap.add_argument("--ngram-max", type=int, default=4)
    ap.add_argument("--ngram-heads", type=int, default=4)
    ap.add_argument("--val-off", action="store_true", help="also validate with the table switched off (zero table)")
    a = ap.parse_args()
    if a.table_dropout and not a.base:
        ap.error("--table-dropout needs --base")
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)

    import token_map
    from table.hasher import Hasher
    from table.module import Table, TableHead, TrainRows, add_reader_lora, lora_state_dict
    from table.qmodel import QModel

    data = Data(a.student, a.teacher, a.input_json, a.val_frac, base_prefix=a.base)
    anchor = Data(a.anchor_student, a.anchor_target, None, 0.0) if a.anchor_share > 0 else None
    json.dump({"val_groups": sorted({it[0] for it in data.val}), "n_train_texts": len(data.train),
               "n_val_texts": len(data.val)}, open(os.path.join(a.out, "split.json"), "w"), indent=1)
    dev = a.device
    cpu = dev == "cpu"
    # all experts streamed (pinned loop core), so the activations of 4 096-token steps fit (results/phase2_1d)
    q = QModel(a.model, device=dev, dtype=torch.float32 if cpu else torch.bfloat16, attn="eager",
               resident=(), stream_budget_gb=2.2)
    if cpu:
        torch.cuda.max_memory_allocated = lambda: 0
    m = q.model
    m.train()                               # checkpointing is done by table/fastfwd.py
    ckdir = os.path.join(a.out, "ckpt")
    tab, params_adam, lora_cfg = None, [], None
    if a.arm in ("table", "table_lora"):
        if a.resume and os.path.exists(os.path.join(ckdir, "meta.json")):
            tab = Table.load(m, ckdir, device=dev)
            tab.remove()
        else:
            tm, pad = token_map.token_map()
            classes = None
            if a.kp_heads:
                from transformers import AutoTokenizer
                from table.hasher import make_chain_classes
                classes = make_chain_classes(AutoTokenizer.from_pretrained(token_map.HF_DIR))
            hasher = Hasher(tm, pad, layer_id=a.layer, max_ngram=a.ngram_max, n_heads=a.ngram_heads,
                            rows_per_head=a.rows_per_head, context=a.keys == "ngram", kp_heads=a.kp_heads,
                            chain_classes=classes, kp_rows_per_head=a.kp_rows_per_head or None)
            allowed = torch.from_numpy(np.load(a.allowed_rows)) if a.allowed_rows else None
            rows = TrainRows(hasher.total_rows, 64, seed=a.seed, allowed=allowed)
            head = TableHead(q.cfg.hidden_size, hasher.n_cols, conv_kernel=1).to(dev)   # no conv state in llama.cpp
            tab = Table(m, hasher, rows, head, layer=a.layer)
        tab.remove()                        # no hooks: table/fastfwd.py calls tab.apply at the loop entry
        params_adam.append({"params": list(tab.head.parameters()), "lr": a.head_lr})
    if a.arm in ("lora", "table_lora"):
        if a.lora_layers == "core":
            lo, hi = q.cfg.loop_layer_index_start, q.cfg.loop_layer_index_end - 1
        else:
            lo, hi = map(int, a.lora_layers.split("-"))
        lora_cfg = {"layers": list(range(lo, hi + 1)), "r": a.lora_rank, "alpha": a.lora_alpha}
        add_reader_lora(m, **lora_cfg)
        lora_params = [p for n, p in m.named_parameters() if ".lora_" in n]
        if a.resume and os.path.exists(os.path.join(ckdir, "lora_only.pt")):
            m.load_state_dict(torch.load(os.path.join(ckdir, "lora_only.pt")), strict=False)
        for p in lora_params:
            p.requires_grad_(True)
        params_adam.append({"params": lora_params, "lr": a.lora_lr})
    for g in params_adam:
        for p in g["params"]:
            p.requires_grad_(True)
    opt = torch.optim.AdamW(params_adam, weight_decay=0.0)
    step = 0
    st_path = os.path.join(ckdir, "train_state.pt")
    if a.resume and os.path.exists(st_path):
        st = torch.load(st_path)
        opt.load_state_dict(st["opt"]); step = st["step"]

    best_dir = os.path.join(a.out, "ckpt_best")
    best_path = os.path.join(a.out, "best.json")
    best = json.load(open(best_path)) if a.resume and os.path.exists(best_path) else {"val_kl": float("inf")}

    def save_weights(d):
        os.makedirs(d, exist_ok=True)
        if tab is not None:
            tab.save(d, lora=lora_cfg if a.arm == "table_lora" else None)
        if a.arm == "lora":
            torch.save(lora_state_dict(m), os.path.join(d, "lora_only.pt"))
            json.dump(lora_cfg, open(os.path.join(d, "lora_only.json"), "w"))

    def save():
        save_weights(ckdir)
        torch.save({"opt": opt.state_dict(), "step": step}, st_path)

    def keep_best(kl):
        """the checkpoint evaluated is the one with the lowest validation KL (prereg)"""
        if kl < best["val_kl"] * (1 - a.min_gain):
            best["since_best"] = 0
        else:
            best["since_best"] = best.get("since_best", 0) + 1
        if kl < best["val_kl"]:
            save_weights(best_dir)
            best.update({"val_kl": kl, "step": step})
        json.dump(best, open(best_path, "w"))

    def early_stop(kl, ep):
        """Amendment 2: the first epoch always runs in full; after it, stop when validation has stopped improving
        (patience) or has clearly worsened"""
        if ep < 1 or not a.patience:
            return None
        if best.get("since_best", 0) >= a.patience:
            return f"no new best by {a.min_gain:.1%} in {best['since_best']} validations"
        if kl is not None and kl > best["val_kl"] * (1 + a.worse_stop):
            return f"validation KL {kl:.4f} is more than {a.worse_stop:.0%} above the best {best['val_kl']:.4f}"
        return None

    from table.fastfwd import forward_hidden

    def hidden(ids, on=None):
        tok = ids.numpy().astype(np.int64)
        fn = (lambda x: tab.apply(x, tok, on)) if tab is not None else None
        return forward_hidden(m.model, ids, table_fn=fn)

    def dropped(ep, item):
        """table dropout, decided per text and epoch, reproducible on resume"""
        if not a.table_dropout or item[5] is not data:
            return False
        return random.Random(f"{a.seed}:{ep}:{item[1]}").random() < a.table_dropout

    def epoch_items(ep):
        items = list(data.train)
        if anchor is not None:
            n_anchor = int(round(a.anchor_share / (1 - a.anchor_share) * len(items)))
            pool = anchor.train
            rng = random.Random(f"{a.seed}:anchor:{ep}")
            items += [pool[rng.randrange(len(pool))] for _ in range(n_anchor)]
        return items

    def validate(table_on=True):
        m.eval()
        tot, n = torch.zeros(2, device=dev), 0
        with torch.no_grad():
            for batch in data.batches(data.val, a.tokens_per_step, 0):
                ids, pb, ps, ti, tl = make_batch(data, batch, dev)
                on = None if table_on else torch.zeros(len(batch), dtype=torch.bool)
                h = hidden(ids, on)
                tot += loss_fn(q, h[pb.to(dev), ps.to(dev)], ti, tl, grad=False)
                n += ti.shape[0]
        m.train()
        return (tot / n).tolist(), n

    log = open(os.path.join(a.out, "log.jsonl"), "a")
    total_steps = None
    ep = 0
    t_start = time.time()
    if step == 0:
        (ce0, kl0), n0 = validate()
        rec0 = {"step": 0, "val_ce": ce0, "val_kl": kl0, "val_positions": n0}
        if a.val_off and tab is not None:
            rec0["val_kl_table_off"] = validate(False)[0][1]
        log.write(json.dumps(rec0) + "\n"); log.flush()
        print(f"step 0 val ce {ce0:.4f} kl {kl0:.4f}", flush=True)
    done_steps = step
    stop_reason = None
    while True:
        batches = data.batches(epoch_items(ep), a.tokens_per_step, a.seed + ep)
        if total_steps is None:
            total_steps = int(len(batches) * a.epochs)
            if a.max_steps:
                total_steps = min(total_steps, a.max_steps)
        for bi, batch in enumerate(batches):
            k = ep * len(batches) + bi
            if k < done_steps:
                continue
            if step >= total_steps:
                break
            t0 = time.time()
            drop = [dropped(ep, it) for it in batch]
            ids, pb, ps, ti, tl = make_batch(data, batch, dev, use_base=drop)
            on = torch.tensor([not d for d in drop]) if any(drop) else None
            h = hidden(ids, on)
            hsel = h[pb.to(dev), ps.to(dev)]
            tot = loss_fn(q, hsel, ti, tl)
            n = ti.shape[0]
            (tot[0] / n).backward()
            if tab is not None:
                tab.step_rows(a.row_lr)
            opt.step(); opt.zero_grad(set_to_none=True)
            step += 1
            dt = time.time() - t0
            rec = {"step": step, "epoch": ep, "ce": float(tot[0] / n), "kl": float(tot[1] / n), "targets": n,
                   "tokens": int(ids.numel()), "sec": round(dt, 2), "tok_s": round(ids.numel() / dt, 1),
                   "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2), "dropped": int(sum(drop)),
                   "anchor": int(sum(it[5] is not data for it in batch))}
            if tab is not None:
                rec["gate_bias"] = float(tab.head.gate_bias)
            log.write(json.dumps(rec) + "\n"); log.flush()
            if step % 10 == 0:
                el = time.time() - t_start
                print(f"step {step}/{total_steps} ce {rec['ce']:.4f} kl {rec['kl']:.4f} {rec['tok_s']} tok/s "
                      f"elapsed {el / 60:.1f} min", flush=True)
            if step % a.save_every == 0:
                save()
            if step % a.val_every == 0:
                (ce, kl), nv = validate()
                rv = {"step": step, "val_ce": ce, "val_kl": kl, "val_positions": nv}
                if a.val_off and tab is not None:
                    rv["val_kl_table_off"] = validate(False)[0][1]
                log.write(json.dumps(rv) + "\n")
                log.flush()
                print(f"step {step} val ce {ce:.4f} kl {kl:.4f}", flush=True)
                keep_best(kl)
                stop_reason = early_stop(kl, ep)
                if stop_reason:
                    break
        if step >= total_steps or stop_reason:
            break
        ep += 1
        stop_reason = early_stop(None, ep)  # the first epoch has ended: go on only if validation still improves
        if stop_reason:
            break
    if stop_reason:
        log.write(json.dumps({"step": step, "early_stop": stop_reason, "epoch": ep}) + "\n"); log.flush()
        print(f"early stop at step {step} (epoch {ep}): {stop_reason}", flush=True)
    save()
    (ce, kl), nv = validate()
    log.write(json.dumps({"step": step, "val_ce": ce, "val_kl": kl, "val_positions": nv, "final": True}) + "\n")
    log.close()
    keep_best(kl)
    print(f"done: step {step} val ce {ce:.4f} kl {kl:.4f}", flush=True)


if __name__ == "__main__":
    main()
