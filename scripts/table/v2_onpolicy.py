"""Mini v2 of the S table (prereg/phase2_s_v2_mini.md): on-policy texts, "do nothing unless the teacher is sure"
targets, rows outside the v2 texts silenced. Steps (OUT = runs/v2mini):

  v2_onpolicy.py tasks [--n 150]          stratified task sample from the S training tasks -> OUT/tasks.json
  v2_onpolicy.py gen --port 8087          the model's own answers, no docs (llama-server must be up)   -> OUT/gen.jsonl
  v2_onpolicy.py inputs                   teachercap inputs: OUT/teacher_in.txt (docs prefix), OUT/student.txt
                                          (no docs), OUT/input.json (group meta for train_s.py)
  (teachercap: OUT/teacher.* from teacher_in.txt, OUT/base.* from student.txt, both on the base GGUF)
  v2_onpolicy.py targets                  OUT/target.{rec.bin,index.txt} + OUT/target_stats.json
  v2_onpolicy.py init --src runs/s_train/table/ckpt_best   OUT/train/ckpt: the S table with every row that the v2
                                          texts never read set to zero and the row accumulators reset

Target rule per position (prereg): the teacher (same model, docs in context) is used only where it is sure and
disagrees with the model on a name that the task's verified answer uses: teacher top-1 probability >= P_SURE, teacher
top-1 != base top-1, the top-1 token is a name piece (letters, digits, underscore; >= 3 chars) that occurs in the
task's verified texts. There the target is the teacher's top-32 sharpened (log-probs / TAU). Everywhere else the
target is the base model's own top-32 (the table must change nothing).
"""
import argparse
import collections
import json
import os
import random
import re
import shutil
import sys
import threading
import urllib.request

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts", "teacher"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
OUT = os.path.join(ROOT, "runs", "v2mini")
K = 32
P_SURE, TAU = 0.6, 0.5
MSG_MODEL = "<|message_model|>"
BUDGET, N_PREDICT, SEED = 2560, 3800, 5000   # sequences stay under the 4 096-token training step


def prep():
    import prep as p
    return p


def task_rows():
    rows = collections.OrderedDict()
    for r in prep().load_rows():
        rows.setdefault(r["task_id"], []).append(r)
    return rows


def cmd_tasks(a):
    rows = task_rows()
    by = collections.defaultdict(list)
    for tid, rs in rows.items():
        by[rs[0]["area"]].append(tid)
    rng = random.Random(20261203)
    per = a.n // len(by)
    pick = []
    for area in sorted(by):
        ids = sorted(by[area])
        rng.shuffle(ids)
        pick += ids[:per]
    os.makedirs(OUT, exist_ok=True)
    json.dump({"tasks": pick, "per_area": per, "areas": sorted(by)}, open(f"{OUT}/tasks.json", "w"), indent=1)
    print(len(pick), "tasks,", per, "per area over", len(by), "areas")


def cmd_gen(a):
    import sp_options
    p = prep()
    tok = p.tokenizer()
    rows = task_rows()
    tasks = json.load(open(f"{OUT}/tasks.json"))["tasks"]
    path = f"{OUT}/gen.jsonl"
    done = {json.loads(line)["task_id"] for line in open(path)} if os.path.exists(path) else set()
    todo = [t for t in tasks if t not in done]
    msg = p.enc(tok, MSG_MODEL)
    sp = argparse.Namespace(min_p=0.05, budget=BUDGET, budget_message=sp_options.BUDGET_MESSAGE)
    lock = threading.Lock()
    print(len(todo), "to generate", flush=True)

    def one(k, tid):
        prefix = p.enc(tok, p.student_prefix_text(rows[tid][0]["prompt"]))
        body = dict(prompt=prefix + msg, n_predict=N_PREDICT, temperature=1.0, top_p=1.0, top_k=0, seed=SEED + k,
                    cache_prompt=False, stop=[p.END], return_tokens=True, **sp_options.fields(sp))
        req = urllib.request.Request(f"http://127.0.0.1:{a.port}/completion", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        r = json.loads(urllib.request.urlopen(req, timeout=7200).read())
        rec = {"task_id": tid, "prefix": prefix, "text": msg + r["tokens"], "stop_type": r.get("stop_type"),
               "tokens_predicted": r["tokens_predicted"]}
        with lock:
            with open(path, "a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(rec) + "\n")
            print(tid, rec["stop_type"], rec["tokens_predicted"], flush=True)

    sem = threading.Semaphore(3)
    ths = []

    def run(k, tid):
        with sem:
            one(k, tid)
    for k, tid in enumerate(todo):
        t = threading.Thread(target=run, args=(tasks.index(tid), tid))
        t.start(); ths.append(t)
    for t in ths:
        t.join()
    print("GEN_DONE")


def cmd_inputs(a):
    p = prep()
    tok = p.tokenizer()
    rows = task_rows()
    end = p.enc(tok, p.END)
    meta = {"groups": []}
    nt = 0
    with open(f"{OUT}/teacher_in.txt", "w", newline="\n") as ft, open(f"{OUT}/student.txt", "w", newline="\n") as fs:
        for line in open(f"{OUT}/gen.jsonl"):
            g = json.loads(line)
            tid = g["task_id"]
            text = g["text"] + (end if g["stop_type"] == "eos" else [])
            tp = p.enc(tok, p.prefix_text(p.teacher_user(rows[tid][0])))
            for f, pre in ((ft, tp), (fs, g["prefix"])):
                f.write(f"G {tid}\n{' '.join(map(str, pre))}\nT {tid}#own\n{' '.join(map(str, text))}\n")
            meta["groups"].append({"id": tid, "area": rows[tid][0]["area"], "domain": rows[tid][0]["domain"]})
            nt += len(text)
    json.dump(meta, open(f"{OUT}/input.json", "w"), indent=1)
    print(len(meta["groups"]), "groups,", nt, "text tokens")


def load_rec(prefix):
    import check
    idx, raw = check.load(prefix)
    return {t: (off, n) for g, t, off, n, _ in idx}, raw


NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{2,}$")


def cmd_targets(a):
    p = prep()
    tok = p.tokenizer()
    rows = task_rows()
    wt, rt = load_rec(f"{OUT}/teacher")
    wb, rb = load_rec(f"{OUT}/base")
    piece_cache = {}

    def piece(i):
        if i not in piece_cache:
            piece_cache[i] = tok.decode([int(i)]).strip()
        return piece_cache[i]
    out_rows, index = [], []
    st = collections.Counter()
    off = 0
    for tid_text, (ot, n) in wt.items():
        ob, nb = wb[tid_text]
        assert n == nb, tid_text
        tid = tid_text.split("#")[0]
        verified = "\n".join(r["text"] for r in rows[tid])
        T, B = rt[ot:ot + n].copy(), rb[ob:ob + n].copy()
        t_ids, b_ids = T[:, 1:1 + K].view(np.int32), B[:, 1:1 + K].view(np.int32)
        t_lp = T[:, 1 + K:]
        lt = t_lp - np.logaddexp.reduce(t_lp, axis=1, keepdims=True)
        sure = np.exp(lt[:, 0]) >= P_SURE
        differ = t_ids[:, 0] != b_ids[:, 0]
        out = B.copy()
        for j in np.nonzero(sure & differ)[0]:
            s = piece(t_ids[j, 0])
            st["sure_and_differ"] += 1
            if NAME.match(s) and s in verified:
                sl = lt[j] / TAU
                out[j] = T[j]
                out[j, 1 + K:] = sl - np.logaddexp.reduce(sl)
                st["teacher_positions"] += 1
        st["positions"] += n
        out_rows.append(out)
        index.append(f"{tid} {tid_text} {off} {n} 0.0")
        off += n
    np.concatenate(out_rows).astype(np.float32).tofile(f"{OUT}/target.rec.bin")
    open(f"{OUT}/target.index.txt", "w", newline="\n").write("\n".join(index) + "\n")
    st = dict(st)
    st["teacher_share"] = st.get("teacher_positions", 0) / st["positions"]
    json.dump(st, open(f"{OUT}/target_stats.json", "w"), indent=1)
    print(st)


def cmd_init(a):
    sys.path.insert(0, ROOT)
    from table.hasher import Hasher
    import check
    dst = f"{OUT}/train/ckpt"
    if os.path.exists(dst):
        sys.exit(f"{dst} exists")
    os.makedirs(dst)
    for f in os.listdir(a.src):
        if f not in ("rows.npy", "rows_acc.npy"):
            shutil.copy(os.path.join(a.src, f), dst)
    h = Hasher.load(os.path.join(a.src, "hasher.json"))
    used = np.zeros(h.total_rows, dtype=bool)
    for g in check.read_input(f"{OUT}/student.txt"):
        seq = np.asarray(g["prefix"] + g["texts"][0][1], dtype=np.int64)[None]
        used[h.ids(seq).reshape(-1)] = True
    rows = np.load(os.path.join(a.src, "rows.npy"))
    rows[~used] = 0.0
    np.save(os.path.join(dst, "rows.npy"), rows)
    np.save(os.path.join(dst, "rows_acc.npy"), np.zeros(h.total_rows, dtype=np.float32))
    json.dump({"src": a.src, "rows_read_by_v2_texts": int(used.sum()), "rows": int(h.total_rows)},
              open(f"{OUT}/init_stats.json", "w"), indent=1)
    print("rows kept", int(used.sum()), "of", h.total_rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["tasks", "gen", "inputs", "targets", "init"])
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--port", type=int, default=8087)
    ap.add_argument("--src", default=os.path.join(ROOT, "runs", "s_train", "table", "ckpt_best"))
    a = ap.parse_args()
    globals()["cmd_" + a.cmd](a)


if __name__ == "__main__":
    main()
