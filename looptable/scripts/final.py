"""Phase 4 final run, driven by a committed pre-registration file.

Usage: final.py prereg/first.yaml
Steps (each skipped if its output already exists, so a stopped run can be started again):
  A0: held-out questions at the pre-registered loop counts; guard.
  A1: held-out questions with their supporting documents in the prompt.
  A2: train the table on the full training text with the pre-registered settings, save it, evaluate, guard.
  A3: train LoRA the same way, save it, evaluate, guard.
Outputs: runs/<run_name>/ (rows_<arm>.jsonl, guard_<arm>.json, train_<arm>.json, events.jsonl, config.json).
"""

import json
import sys
from pathlib import Path

import torch
import yaml

from looptable.data import cloze_items, load_dataset
from looptable.experiment import (
    Logger,
    attach_lora,
    attach_table,
    eval_cloze,
    eval_questions,
    git_state,
    gpu_stats,
    guard,
    summarize,
    train,
    trainable_params,
)
from looptable.ouro import DATA_DIR, load_ouro

REPO = Path(__file__).resolve().parents[1]


def write_rows(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def main(prereg_path):
    pre = yaml.safe_load(Path(prereg_path).read_text())
    run = DATA_DIR / "runs" / pre["run_name"]
    run.mkdir(parents=True, exist_ok=True)
    log = Logger(run / "events.jsonl")
    gs = git_state(REPO)
    log("start", git=gs, prereg=str(prereg_path), gpu=gpu_stats())
    if gs["dirty"]:
        log("warning", msg="working tree is dirty")
    (run / "config.json").write_text(json.dumps({"prereg": pre, "git": gs}, indent=1))

    ds = load_dataset(DATA_DIR / "data" / pre["data"]["file"])
    docs_by_id = {d["doc_id"]: d["text"] for d in ds["docs"]}
    questions = [q for q in ds["questions"] if q["split"] == "heldout"]
    assert len(questions) == pre["data"]["n_heldout_questions"], len(questions)
    train_docs = ds["docs"]
    loops = pre["eval"]["loops"]
    g = json.loads((DATA_DIR / "data" / pre["guard"]["file"]).read_text())
    passages, arc = g["wikitext_passages"], g["arc_easy"]

    model, tok = load_ouro()
    for arm in pre["arms_order"]:
        rows_path = run / f"rows_{arm}.jsonl"
        if rows_path.exists():
            log("skip_arm", arm=arm)
            continue
        log("arm_start", arm=arm, gpu=gpu_stats())
        att, target = None, model
        if arm == "A2":
            cfg = pre["arms"]["A2"]
            att = attach_table(model, tok, cfg)
            ckpt = run / "table_A2.pt"
            if ckpt.exists():
                att.table.load_state_dict(torch.load(ckpt))
                log("loaded", path=str(ckpt))
            else:
                summ = train(model, tok, trainable_params(att.table), train_docs, epochs=cfg["epochs"],
                             lr=cfg["lr"], batch_size=cfg["batch_size"], log=log, seed=cfg.get("seed", 0))
                (run / "train_A2.json").write_text(json.dumps(summ, indent=1))
                torch.save(att.table.state_dict(), ckpt)
        elif arm == "A3":
            cfg = pre["arms"]["A3"]
            target = attach_lora(model, cfg)
            ckpt = run / "lora_A3"
            if (ckpt / "adapter_model.safetensors").exists():
                from peft import set_peft_model_state_dict
                from safetensors.torch import load_file
                set_peft_model_state_dict(target, load_file(str(ckpt / "adapter_model.safetensors")))
                log("loaded", path=str(ckpt))
            else:
                summ = train(target, tok, trainable_params(target), train_docs, epochs=cfg["epochs"],
                             lr=cfg["lr"], batch_size=cfg["batch_size"], log=log, seed=cfg.get("seed", 0))
                (run / "train_A3.json").write_text(json.dumps(summ, indent=1))
                target.save_pretrained(str(ckpt))
        if arm in pre.get("exploratory", {}).get("dev_cloze_arms", []):
            # exploratory, dev people only: completion in the training wording at every loop count
            cz = cloze_items(ds, {p["pid"] for p in ds["people"] if p["split"] == "dev"})
            cres = {}
            for T in loops:
                acc, preds = eval_cloze(target, tok, cz, loops=T)
                cres[f"T{T}"] = {"acc": round(acc, 4), "hits": [int(p.strip().lower().startswith(c["gold"].lower()))
                                                                for p, c in zip(preds, cz, strict=True)]}
                log("dev_cloze", arm=arm, loops=T, acc=round(acc, 4))
            (run / f"devcloze_{arm}.json").write_text(json.dumps(cres))
        rows = eval_questions(target, tok, questions, docs_by_id, arm=arm, loops_list=loops, log=log)
        if arm in pre["guard"]["arms"]:
            gr = guard(target, tok, passages, arc, loops=pre["guard"]["loops"])
            (run / f"guard_{arm}.json").write_text(json.dumps(gr))
            log("guard", arm=arm, **{k: v for k, v in gr.items() if k != "arc_per_item_norm"})
        write_rows(rows_path, rows)
        log("arm_end", arm=arm, summary=summarize(rows), gpu=gpu_stats())
        if att is not None:
            att.remove()
        if arm == "A3":
            model = target.unload()
        del target
        torch.cuda.empty_cache()
    log("done", gpu=gpu_stats())


if __name__ == "__main__":
    main(sys.argv[1])
