"""S0: download the round's data (download only), check licences, tokenize, and split it.

Sources (licences checked on 2026-11-23, recorded in NOTICE):
- General English text: FineWeb-Edu (HuggingFaceFW/fineweb-edu, ODC-By 1.0), the first shard of the newest
  Common Crawl dump in the dataset (the newest dump is the one the frozen model is least likely to have seen).
- Code: codeparrot/github-code-clean (dataset card: Apache-2.0; every file keeps its own licence, given in the
  `license` column). Only files under permissive licences are kept (PERMISSIVE below).
- Guard: MMLU test (cais/mmlu, MIT), 500 items drawn with a seed; WikiText-103 and ARC-Easy come from the first
  round's guard_s0.json (Salesforce/wikitext CC BY-SA 3.0, allenai/ai2_arc CC BY-SA 4.0). Evaluation only.

Splits (fixed by seed 0 here, before any run):
- text: documents are split by document; code: files are split by repository (no repository is in two parts);
- held-out: 500 text + 500 code passages (the first <= 1024 tokens of a document of >= 128 tokens), final only;
- dev: 200 text + 200 code passages, for every choice;
- train: the remaining documents, shuffled, joined with the end-of-text token, one token stream per domain.
Output in $LOOPTABLE_DATA/data/loopie/: train_text.npy, train_code.npy (uint32), eval.json (dev and held-out
passages as token ids, with source ids), mmlu500.json, manifest.json (sources, files, counts, licences).
"""

import hashlib
import json
import os
import random
import sys
import time

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

DATA = os.environ.get("LOOPTABLE_DATA", os.path.expanduser("~/looptable-data"))
MODEL = os.environ.get("LOOPIE_MODEL", f"{DATA}/models/Loopie-6B-A0.6B-preview")
OUT = f"{DATA}/data/loopie"
RAW = f"{DATA}/cache/raw"
os.makedirs(OUT, exist_ok=True)
os.makedirs(RAW, exist_ok=True)

TRAIN_TOKENS_PER_DOMAIN = 7_000_000  # 5M per domain is the most a 10M-token run can use; the rest is headroom
N_HELDOUT, N_DEV = 500, 200
MIN_TOKENS, MAX_PASSAGE = 128, 1024
MAX_CODE_CHARS = 100_000
PERMISSIVE = {"mit", "apache-2.0", "bsd-3-clause", "bsd-2-clause", "isc", "cc0-1.0", "unlicense"}
SEED = 0


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def newest_fineweb_shard(api):
    files = [f for f in api.list_repo_files("HuggingFaceFW/fineweb-edu", repo_type="dataset")
             if f.startswith("data/CC-MAIN-") and f.endswith(".parquet")]
    dumps = sorted({f.split("/")[1] for f in files})
    newest = dumps[-1]
    shard = sorted(f for f in files if f.split("/")[1] == newest)[0]
    return newest, shard, dumps


def main():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    eos = tok.convert_tokens_to_ids("<|endoftext|>")
    api = HfApi()
    manifest = {"seed": SEED, "eos_id": eos, "tokenizer": MODEL, "sources": {}}
    rng = random.Random(SEED)

    # ---------------- text ----------------
    newest, shard, dumps = newest_fineweb_shard(api)
    log(f"FineWeb-Edu: {len(dumps)} dumps, newest {newest}, shard {shard}")
    p = hf_hub_download("HuggingFaceFW/fineweb-edu", shard, repo_type="dataset", local_dir=RAW)
    pf = pq.ParquetFile(p)
    need_docs_tokens = TRAIN_TOKENS_PER_DOMAIN + (N_HELDOUT + N_DEV) * MAX_PASSAGE * 2
    docs, ntok = [], 0
    for rg in range(pf.num_row_groups):
        t = pf.read_row_group(rg, columns=["text", "id", "url", "language"]).to_pylist()
        texts = [r["text"] for r in t if r.get("language", "en") == "en"]
        ids = [r["id"] for r in t if r.get("language", "en") == "en"]
        enc = tok(texts, add_special_tokens=False).input_ids
        for i, e in zip(ids, enc):
            docs.append((i, e))
            ntok += len(e)
        if ntok >= need_docs_tokens:
            break
    log(f"text: {len(docs)} documents, {ntok} tokens read")
    manifest["sources"]["text"] = {
        "dataset": "HuggingFaceFW/fineweb-edu", "licence": "ODC-By 1.0", "dump": newest, "file": shard,
        "sha256": sha(p), "documents_read": len(docs), "tokens_read": ntok,
    }

    # ---------------- code ----------------
    code_files = sorted(f for f in api.list_repo_files("codeparrot/github-code-clean", repo_type="dataset")
                        if f.startswith("data/train-") and f.endswith(".parquet"))
    code_docs, ctok, lic_counts, lang_counts, used_files = [], 0, {}, {}, []
    for f in code_files[:4]:
        p = hf_hub_download("codeparrot/github-code-clean", f, repo_type="dataset", local_dir=RAW)
        used_files.append({"file": f, "sha256": sha(p)})
        tab = pq.read_table(p, columns=["code", "repo_name", "path", "language", "license"]).to_pylist()
        keep = [r for r in tab if r["license"] in PERMISSIVE and len(r["code"]) <= MAX_CODE_CHARS]
        log(f"code {f}: {len(tab)} files, {len(keep)} under permissive licences and <= {MAX_CODE_CHARS} chars")
        enc = tok([r["code"] for r in keep], add_special_tokens=False).input_ids
        for r, e in zip(keep, enc):
            code_docs.append((r["repo_name"], r["path"], e))
            ctok += len(e)
            lic_counts[r["license"]] = lic_counts.get(r["license"], 0) + 1
            lang_counts[r["language"]] = lang_counts.get(r["language"], 0) + 1
        if ctok >= need_docs_tokens:
            break
    log(f"code: {len(code_docs)} files, {ctok} tokens read")
    manifest["sources"]["code"] = {
        "dataset": "codeparrot/github-code-clean", "licence": "dataset Apache-2.0; per-file licences, kept: "
        + ", ".join(sorted(PERMISSIVE)), "files": used_files, "files_kept": len(code_docs), "tokens_read": ctok,
        "licence_counts": lic_counts, "language_counts": lang_counts,
    }

    # ---------------- splits ----------------
    def take_passages(units, n_needed):
        out = []
        for u in units:
            if len(out) >= n_needed:
                break
            for d in u["docs"]:
                if len(d[-1]) >= MIN_TOKENS:
                    out.append(d)
                    break  # one passage per unit (document or repository)
        return out

    # text: units are documents
    rng.shuffle(docs)
    t_units = [{"key": d[0], "docs": [d]} for d in docs]
    heldout_t = t_units[:N_HELDOUT * 2]
    dev_t = t_units[N_HELDOUT * 2: N_HELDOUT * 2 + N_DEV * 2]
    train_t = t_units[N_HELDOUT * 2 + N_DEV * 2:]
    # code: units are repositories
    repos = {}
    for d in code_docs:
        repos.setdefault(d[0], []).append(d)
    repo_names = sorted(repos)
    rng.shuffle(repo_names)
    c_units = [{"key": r, "docs": repos[r]} for r in repo_names]
    # reserve repositories for held-out and dev until enough passages are found; the rest is training
    ho_c, dv_c, i = [], [], 0
    while len([u for u in ho_c if any(len(d[-1]) >= MIN_TOKENS for d in u["docs"])]) < N_HELDOUT:
        ho_c.append(c_units[i]); i += 1
    while len([u for u in dv_c if any(len(d[-1]) >= MIN_TOKENS for d in u["docs"])]) < N_DEV:
        dv_c.append(c_units[i]); i += 1
    train_c = c_units[i:]

    def passages(units, n, domain):
        ps = take_passages(units, n)
        assert len(ps) == n, (domain, len(ps))
        return [{"domain": domain, "source": "/".join(map(str, d[:-1])), "ids": d[-1][:MAX_PASSAGE]} for d in ps]

    ev = {
        "heldout": passages(heldout_t, N_HELDOUT, "text") + passages(ho_c, N_HELDOUT, "code"),
        "dev": passages(dev_t, N_DEV, "text") + passages(dv_c, N_DEV, "code"),
    }
    # held-out and dev text documents that were not used as passages are simply dropped (not trained on)

    def stream(units, limit):
        out, n = [], 0
        for u in units:
            for d in u["docs"]:
                out.append(np.asarray(d[-1] + [eos], dtype=np.uint32))
                n += len(d[-1]) + 1
            if n >= limit:
                break
        return np.concatenate(out)[:limit]

    tr_text = stream(train_t, TRAIN_TOKENS_PER_DOMAIN)
    tr_code = stream(train_c, TRAIN_TOKENS_PER_DOMAIN)
    for name, arr in (("text", tr_text), ("code", tr_code)):
        if len(arr) < TRAIN_TOKENS_PER_DOMAIN:
            log(f"WARNING: only {len(arr)} {name} training tokens")
        np.save(f"{OUT}/train_{name}.npy", arr)
    json.dump(ev, open(f"{OUT}/eval.json", "w"))

    # leak checks: no held-out/dev source in training
    train_keys_t = {u["key"] for u in train_t}
    train_keys_c = {u["key"] for u in train_c}
    for split in ("heldout", "dev"):
        for p_ in ev[split]:
            key = p_["source"] if p_["domain"] == "text" else p_["source"].split("/")[0] + "/" + p_["source"].split("/")[1]
            if p_["domain"] == "text":
                assert key not in train_keys_t
    assert not ({u["key"] for u in ho_c} | {u["key"] for u in dv_c}) & train_keys_c

    manifest["splits"] = {
        "train_tokens": {"text": int(len(tr_text)), "code": int(len(tr_code))},
        "heldout_passages": {"text": N_HELDOUT, "code": N_HELDOUT,
                             "tokens": int(sum(len(p_["ids"]) for p_ in ev["heldout"]))},
        "dev_passages": {"text": N_DEV, "code": N_DEV, "tokens": int(sum(len(p_["ids"]) for p_ in ev["dev"]))},
        "code_repositories": {"heldout": len(ho_c), "dev": len(dv_c), "train": len(train_c)},
        "rule": "text split by document, code split by repository; passages are the first <= 1024 tokens of a "
                "document of >= 128 tokens, one per document or repository",
    }

    # ---------------- MMLU 500 (guard) ----------------
    p = hf_hub_download("cais/mmlu", "all/test-00000-of-00001.parquet", repo_type="dataset", local_dir=RAW)
    rows = pq.read_table(p).to_pylist()
    r2 = random.Random(SEED + 1)
    sel = r2.sample(range(len(rows)), 500)
    mmlu = [{"subject": rows[i]["subject"], "question": rows[i]["question"], "choices": list(rows[i]["choices"]),
             "answer": int(rows[i]["answer"])} for i in sel]
    json.dump(mmlu, open(f"{OUT}/mmlu500.json", "w"))
    manifest["sources"]["mmlu"] = {"dataset": "cais/mmlu", "licence": "MIT", "file": "all/test-00000-of-00001.parquet",
                                   "sha256": sha(p), "items": 500, "seed": SEED + 1}
    manifest["sources"]["guard_s0"] = "first round's guard_s0.json: 200 WikiText-103 test passages, 500 ARC-Easy test items"
    json.dump(manifest, open(f"{OUT}/manifest.json", "w"), indent=1)
    log("done", json.dumps(manifest["splits"]))


if __name__ == "__main__":
    sys.exit(main())
