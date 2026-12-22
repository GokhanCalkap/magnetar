"""Phase 2 dev runs: train one variant (table or LoRA) on the dev text, evaluate on dev questions only.

Dev text = the biographies of the dev people + all company descriptions (a fifth of the final text, so the grid
fits the night). Held-out questions are never read here.

Usage: dev.py RUN_NAME VARIANTS_JSON
VARIANTS_JSON: a list of {"name", "arm": "table"|"lora", "lr", "epochs", "batch_size", ...arm settings}.
Each variant: fresh adapter, training (time cap optional), dev QA at T = 2 and 4 (single- and two-hop), cloze in
the training wording at T = 4; results appended to runs/RUN_NAME/results.jsonl.
"""

import json
import sys
from pathlib import Path

import torch

from looptable.data import cloze_items, load_dataset
from looptable.experiment import (
    Logger,
    attach_lora,
    attach_table,
    eval_cloze,
    eval_questions,
    git_state,
    gpu_stats,
    summarize,
    train,
    trainable_params,
)
from looptable.ouro import DATA_DIR, load_ouro

DATASET = DATA_DIR / "data" / "dataset_p1000_s0.json"


def main(run_name, variants):
    run = DATA_DIR / "runs" / run_name
    run.mkdir(parents=True, exist_ok=True)
    log = Logger(run / "events.jsonl")
    log("start", git=git_state(Path(__file__).resolve().parents[1]), variants=variants, gpu=gpu_stats())
    ds = load_dataset(DATASET)
    docs_by_id = {d["doc_id"]: d["text"] for d in ds["docs"]}
    dev_pids = {p["pid"] for p in ds["people"] if p["split"] == "dev"}
    docs = [d for d in ds["docs"] if (d["kind"] == "bio" and d["pid"] in dev_pids) or d["kind"] == "company"]
    dev_q = [q for q in ds["questions"] if q["split"] == "dev"]
    cz = cloze_items(ds, dev_pids)
    model, tok = load_ouro()
    for v in variants:
        log("variant_start", **v)
        if v["arm"] == "table":
            att = attach_table(model, tok, v)
            target, params = model, trainable_params(att.table)
        else:
            att = None
            target = attach_lora(model, v)
            params = trainable_params(target)

        def ev(target=target):
            acc, _ = eval_cloze(target, tok, cz[:300])
            r = eval_questions(target, tok, dev_q, docs_by_id, arm="dev", loops_list=[4])
            return {"cloze_acc": round(acc, 4), "qa": summarize(r, key=("loops", "hop"))}

        summ = train(target, tok, params, docs, epochs=v["epochs"], lr=v["lr"], batch_size=v.get("batch_size", 16),
                     log=log, max_minutes=v.get("max_minutes"), eval_fn=ev if v.get("eval_every") else None,
                     eval_every_epochs=v.get("eval_every"), seed=v.get("seed", 0), eval_at_end=False)
        rows = eval_questions(target, tok, dev_q, docs_by_id, arm=v["name"], loops_list=[2, 4], log=log)
        cl, _ = eval_cloze(target, tok, cz)
        res = {"variant": v, "train": summ, "dev": summarize(rows, key=("loops", "hop")),
               "dev_by_attr_T4": summarize([r for r in rows if r["loops"] == 4], key=("attr",)),
               "cloze_acc_T4": round(cl, 4)}
        with open(run / "results.jsonl", "a") as f:
            f.write(json.dumps(res) + "\n")
        with open(run / f"rows_{v['name']}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        log("variant_end", name=v["name"], dev=res["dev"], cloze=res["cloze_acc_T4"], minutes=summ["minutes"])
        if att is not None:
            att.remove()
            del att
        else:
            model = target.unload()
        del params, target
        torch.cuda.empty_cache()
    log("done", gpu=gpu_stats())


if __name__ == "__main__":
    name = sys.argv[1]
    arg = sys.argv[2]
    variants = json.loads(Path(arg).read_text()) if arg.endswith(".json") else json.loads(arg)
    main(name, variants)
