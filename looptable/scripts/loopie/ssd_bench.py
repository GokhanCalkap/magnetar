"""S2: can the table be read from the SSD fast enough?

Part A (CPU only): row files of 2^22 rows per head (8 tables, 4.3 GB) and 2^25 rows per head (34 GB, more than
the test system's 15 GB of RAM, so the page cache cannot hold it). For each, the time to read the 8 rows one generated token
needs, one ``pread`` per row, over 2,000 consecutive tokens of real dev text and code (their real row ids), starting
with the file evicted from the page cache (posix_fadvise DONTNEED) and again warm.
Part B (GPU): greedy generation at batch 1 (128 new tokens, 4 prompts: 2 text, 2 code, 64-token prefixes of dev
passages) for the base and for the table read from VRAM, pinned RAM and the SSD (synchronous, and prefetched in a
thread while the layers below the injection point run), each SSD measurement starting from an evicted file. The
table is untrained and its output projection is zero, so every configuration generates exactly the base's tokens
(checked) while doing all the table's work. Two rounds in interleaved order; medians reported, with temperature.
Output: $LOOPTABLE_DATA/runs/loopie_s2/$S2_NAME.json (default ssd_bench; S2_ROUNDS rounds, default 2).
The 2^22 table in VRAM was tried in the first run and does not fit beside the model; later runs skip it.
"""

import json
import os
import statistics
import sys
import time

import numpy as np
import torch

from looptable import loopie, xrun, xtable

OUT = f"{xrun.DATA}/runs/loopie_s2"
TABLES = f"{xrun.DATA}/cache/s2_tables"
os.makedirs(OUT, exist_ok=True)
os.makedirs(TABLES, exist_ok=True)
res = {"start": time.strftime("%Y-%m-%d %H:%M:%S")}
LAYER = int(os.environ.get("S2_LAYER", "2"))
ROUNDS = int(os.environ.get("S2_ROUNDS", "2"))
NAME = os.environ.get("S2_NAME", "ssd_bench")  # a repeat writes to another file (repeat with temperature)


def save():
    json.dump(res, open(f"{OUT}/{NAME}.json", "w"), indent=1)


def row_file(log2: int, canon) -> tuple[str, xtable.Hasher]:
    h = xtable.Hasher(canon, rows=2 ** log2, heads=4, seed=0)
    path = f"{TABLES}/rows_2e{log2}.bin"
    want = h.total_rows * 64 * 2
    if not (os.path.exists(path) and os.path.getsize(path) == want):
        t = time.time()
        xtable.write_row_file(path, n_rows=h.total_rows, dim=64, seed=log2)
        os.sync()
        xrun.log(f"wrote {path}: {want / 1e9:.1f} GB in {time.time() - t:.0f} s")
    return path, h


def part_a(canon, files):
    ps = xrun.eval_passages("dev")
    ids = torch.tensor([t for p in ps[:20] for t in p["ids"]][:1000] + [t for p in ps[200:220] for t in p["ids"]][:1000])
    out = {}
    for log2, (path, h) in files.items():
        idx = h.indices(ids.unsqueeze(0))[0]  # (2000, 8)
        st = xtable.FileStore(path, dim=64, device="cpu")
        r = {}
        for mode in ("cold", "warm"):
            if mode == "cold":
                st.drop_cache()
            ts = []
            for i in range(idx.shape[0]):
                t = time.perf_counter()
                st.read_cpu(idx[i:i + 1])
                ts.append((time.perf_counter() - t) * 1e3)
            ts.sort()
            r[mode] = {"ms_per_token_median": ts[len(ts) // 2], "p90": ts[int(len(ts) * 0.9)],
                       "p99": ts[int(len(ts) * 0.99)], "mean": sum(ts) / len(ts), "tokens": len(ts)}
        st.close()
        out[f"2^{log2}"] = {"file_gb": os.path.getsize(path) / 1e9, **r}
        xrun.log(f"part A 2^{log2}: {out[f'2^{log2}']}")
    return out


def main():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(xrun.MODEL)
    canon = xrun.canon_map(tok)
    files = {22: row_file(22, canon), 25: row_file(25, canon)}
    res["part_a"] = part_a(canon, files)
    res["ram_gb_wsl"] = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    save()
    if "--cpu-only" in sys.argv:
        return

    other = xrun.other_gpu_users_gb()
    xrun.log(f"other GPU processes hold {other:.2f} GB")
    if other > 2:
        sys.exit("stop: another process holds more than 2 GB of GPU memory")
    model = loopie.load_loopie_nf4(xrun.MODEL, log=xrun.log)
    loopie.patch_attention(True)
    ps = xrun.eval_passages("dev")
    prompts = [ps[0]["ids"][:64], ps[1]["ids"][:64], ps[200]["ids"][:64], ps[201]["ids"][:64]]
    hidden = model.config.hidden_size

    def gen_all(drop=None):
        outs, secs = [], 0.0
        for p in prompts:
            if drop is not None:
                drop()
            ids, s = loopie.greedy(model, torch.tensor([p], device="cuda"), 128)
            outs.append(ids[0, 64:].tolist())
            secs += s
        return outs, 4 * 128 / secs

    def make(log2, kind, prefetch=False):
        path, h = files[log2]
        h = xtable.Hasher(canon, rows=2 ** log2, heads=4, seed=0).to("cuda")
        head = xtable.TableHead(hidden, h.n_tables, 64, -4.0).cuda()  # zero output projection
        if kind == "ssd":
            store = xtable.FileStore(path, dim=64, device="cuda")
        else:
            rows = torch.from_numpy(np.fromfile(path, dtype=np.int16)).view(torch.bfloat16).view(-1, 64)
            store = xtable.GPUStore(rows) if kind == "vram" else xtable.RAMStore(rows)
            del rows
        att = xtable.LoopieTable(model, h, head, layer=LAYER, site="layer", store=store, prefetch=prefetch)
        return att, store

    configs = [("base", None, None, False), ("ram_2e22", 22, "ram", False),
               ("ssd_2e22_sync", 22, "ssd", False), ("ssd_2e22_prefetch", 22, "ssd", True),
               ("ssd_2e25_sync", 25, "ssd", False), ("ssd_2e25_prefetch", 25, "ssd", True)]
    base_out, _ = gen_all()  # warm-up and reference tokens
    runs = {c[0]: [] for c in configs}
    same = {}
    res["rounds"] = ROUNDS
    for rnd in range(ROUNDS):
        order = configs if rnd % 2 == 0 else list(reversed(configs))
        for name, log2, kind, pf in order:
            if log2 is None:
                outs, tps = gen_all()
            else:
                try:
                    att, store = make(log2, kind, pf)
                except (RuntimeError, torch.OutOfMemoryError) as e:
                    runs[name].append({"error": str(e)[:200]})
                    xrun.log(name, "failed", str(e)[:200])
                    continue
                outs, tps = gen_all(store.drop_cache if kind == "ssd" else None)
                att.remove()
                del att, store
                torch.cuda.empty_cache()
            same[name] = same.get(name, True) and outs == base_out
            runs[name].append({"tok_per_s": tps, **xrun.gpu_state()})
            xrun.log(name, f"round {rnd}: {tps:.2f} tok/s", xrun.gpu_state(), "same tokens as base:", outs == base_out)
            res["part_b_runs"] = runs
            save()
    summ = {}
    base_tps = statistics.median([r["tok_per_s"] for r in runs["base"]])
    for name in runs:
        ok = [r["tok_per_s"] for r in runs[name] if "tok_per_s" in r]
        if not ok:
            continue
        m = statistics.median(ok)
        summ[name] = {"tok_per_s_median": m, "slowdown_vs_base": 1 - m / base_tps,
                      "added_ms_per_token": 1e3 / m - 1e3 / base_tps, "same_tokens_as_base": same.get(name)}
    res["part_b"] = {"layer": LAYER, "summary": summ}
    res["end"] = time.strftime("%Y-%m-%d %H:%M:%S")
    save()
    xrun.log("summary", json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
