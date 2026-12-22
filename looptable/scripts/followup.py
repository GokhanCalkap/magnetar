"""Follow-up checks F1 (exact-key mask on the saved table) and F2 (table trained at mixed loop counts).

Usage: followup.py prereg/followup.yaml
Driven by the pre-registration; each step is skipped if its output exists, so a stopped run can be started again.
Outputs in runs/<run_name>/: events.jsonl, config.json, f1_<V>.json (dev score, guard, active shares per variant),
f1_choice.json, rows_F1.jsonl, f1_verdict.json, train_F2.json, table_F2.pt, devcloze_F2.json, rows_F2.jsonl,
guard_F2.json, and (if F1 succeeded) rows_F2mask.jsonl, guard_F2mask.json.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

from looptable.data import cloze_items, load_dataset
from looptable.experiment import (
    Logger,
    attach_table,
    eval_cloze,
    eval_questions,
    git_state,
    gpu_stats,
    guard,
    make_prompts,
    summarize,
    tokenize_docs,
    train,
    trainable_params,
)
from looptable.ouro import DATA_DIR, load_ouro
from looptable.table import SeenNgrams

REPO = Path(__file__).resolve().parents[1]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_rows(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def read_rows(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines()]


def acc(rows, loops, hop=1):
    v = [r["correct"] for r in rows if r["loops"] == loops and r["hop"] == hop]
    return float(np.mean(v))


def active_share(seen, tok, texts, max_tokens=None):
    on, n = 0, 0
    for t in texts:
        ids = tok(t, add_special_tokens=False).input_ids
        if max_tokens:
            ids = ids[:max_tokens]
        a = seen.active(torch.tensor([ids], device=seen.canon.device))
        on += int(a.sum())
        n += a.numel()
    return round(on / n, 4)


def damage_checks(gr, base, crit_ratio=1.2, crit_points=0.03):
    return {"ppl_ok": gr["wikitext_ppl"] <= crit_ratio * base["wikitext_ppl"],
            "arc_ok": gr["arc_easy_acc_norm"] >= base["arc_easy_acc_norm"] - crit_points}


def main(prereg_path):
    pre = yaml.safe_load(Path(prereg_path).read_text())
    run = DATA_DIR / "runs" / pre["run_name"]
    base_run = DATA_DIR / "runs" / pre["base_run"]
    run.mkdir(parents=True, exist_ok=True)
    log = Logger(run / "events.jsonl")
    gs = git_state(REPO)
    log("start", git=gs, prereg=str(prereg_path), gpu=gpu_stats())
    if gs["dirty"]:
        log("warning", msg="working tree is dirty")
    data_path = DATA_DIR / "data" / pre["data"]["file"]
    guard_path = DATA_DIR / "data" / pre["guard"]["file"]
    assert sha256(data_path) == pre["data"]["sha256"], "dataset hash differs"
    assert sha256(guard_path) == pre["guard"]["sha256"], "guard data hash differs"
    base_cfg = json.loads((base_run / "config.json").read_text())["prereg"]
    cfg = base_cfg["arms"]["A2"]
    (run / "config.json").write_text(json.dumps({"prereg": pre, "git": gs, "table_cfg": cfg}, indent=1))

    ds = load_dataset(data_path)
    docs_by_id = {d["doc_id"]: d["text"] for d in ds["docs"]}
    heldout = [q for q in ds["questions"] if q["split"] == "heldout"]
    dev_single = [q for q in ds["questions"] if q["split"] == "dev" and q["hop"] == 1]
    loops = pre["eval"]["loops"]
    gd = json.loads(guard_path.read_text())
    passages, arc = gd["wikitext_passages"], gd["arc_easy"]
    base_guard = pre["guard"]["base"]

    model, tok = load_ouro()
    att = attach_table(model, tok, cfg)
    seen_all = SeenNgrams.from_sequences(att.table.canon.cpu(), tokenize_docs(tok, ds["docs"]), orders=(2, 3))
    seen_all.to(model.device)
    log("seen_ngrams", **{f"n_{n}gram": int(k.numel()) for n, k in seen_all.keys.items()})
    variants = {"V1": seen_all, "V2": seen_all.with_orders((3,))}
    heldout_prompts = make_prompts(heldout, docs_by_id, with_context=False)

    # ---------------- F1 ----------------
    att.table.load_state_dict(torch.load(base_run / "table_A2.pt"))
    log("loaded", path=str(base_run / "table_A2.pt"))
    f1 = {}
    for name, seen in variants.items():
        p = run / f"f1_{name}.json"
        if p.exists():
            f1[name] = json.loads(p.read_text())
            continue
        att.mask = seen
        rows = eval_questions(model, tok, dev_single, docs_by_id, arm=f"F1{name}", loops_list=[4], log=log)
        gr = guard(model, tok, passages, arc, loops=pre["guard"]["loops"])
        rec = {"variant": name, "dev_single_T4": acc(rows, 4), "n_dev": len(dev_single),
               "dev_correct": [r["correct"] for r in rows],
               "guard": gr, "damage": damage_checks(gr, base_guard),
               "active_share_wikitext": active_share(seen, tok, passages, max_tokens=256),
               "active_share_heldout_prompts": active_share(seen, tok, heldout_prompts)}
        p.write_text(json.dumps(rec))
        log("f1_variant", **{k: v for k, v in rec.items() if k not in ("dev_correct", "guard")},
            wikitext_ppl=gr["wikitext_ppl"], arc_easy_acc_norm=gr["arc_easy_acc_norm"])
        f1[name] = rec

    choice_path = run / "f1_choice.json"
    if choice_path.exists():
        chosen = json.loads(choice_path.read_text())["chosen"]
    else:
        a, b = f1["V1"], f1["V2"]
        if abs(a["dev_single_T4"] - b["dev_single_T4"]) > 0.02:
            chosen, why = ("V1", "dev") if a["dev_single_T4"] > b["dev_single_T4"] else ("V2", "dev")
        else:
            sa, sb = sum(a["damage"].values()), sum(b["damage"].values())
            if sa != sb:
                chosen, why = ("V1", "guard criteria met") if sa > sb else ("V2", "guard criteria met")
            else:
                chosen = "V1" if a["guard"]["wikitext_ppl"] <= b["guard"]["wikitext_ppl"] else "V2"
                why = "lower perplexity"
        choice_path.write_text(json.dumps({"chosen": chosen, "reason": why,
                                           "dev_single_T4": {k: v["dev_single_T4"] for k, v in f1.items()}}))
        log("f1_choice", chosen=chosen, reason=why)

    rows_f1 = run / "rows_F1.jsonl"
    if not rows_f1.exists():
        att.mask = variants[chosen]
        rows = eval_questions(model, tok, heldout, docs_by_id, arm="F1", loops_list=loops, log=log)
        write_rows(rows_f1, rows)
        log("arm_end", arm="F1", summary=summarize(rows), gpu=gpu_stats())
    rows = read_rows(rows_f1)
    gr = f1[chosen]["guard"]
    dmg = damage_checks(gr, base_guard)
    held_t4 = acc(rows, 4)
    verdict = {"chosen": chosen, "heldout_single_T4": held_t4, "wikitext_ppl": gr["wikitext_ppl"],
               "arc_easy_acc_norm": gr["arc_easy_acc_norm"], "damage_removed": dmg["ppl_ok"] and dmg["arc_ok"],
               "facts_kept": held_t4 >= 0.110}
    verdict["success"] = verdict["damage_removed"] and verdict["facts_kept"]
    (run / "f1_verdict.json").write_text(json.dumps(verdict, indent=1))
    log("f1_verdict", **verdict)
    att.mask = None

    # ---------------- F2 ----------------
    att.remove()
    att = attach_table(model, tok, cfg)  # fresh table, same seed as final1
    ckpt = run / "table_F2.pt"
    if ckpt.exists():
        att.table.load_state_dict(torch.load(ckpt))
        log("loaded", path=str(ckpt))
    else:
        summ = train(model, tok, trainable_params(att.table), ds["docs"], epochs=cfg["epochs"], lr=cfg["lr"],
                     batch_size=cfg["batch_size"], log=log, seed=cfg.get("seed", 0),
                     loop_choices=[1, 2, 3, 4], loop_seed=1000)
        (run / "train_F2.json").write_text(json.dumps(summ, indent=1))
        torch.save(att.table.state_dict(), ckpt)
    if not (run / "devcloze_F2.json").exists():
        cz = cloze_items(ds, {p["pid"] for p in ds["people"] if p["split"] == "dev"})
        cres = {}
        for T in loops:
            a, preds = eval_cloze(model, tok, cz, loops=T)
            cres[f"T{T}"] = {"acc": round(a, 4), "hits": [int(p.strip().lower().startswith(c["gold"].lower()))
                                                          for p, c in zip(preds, cz, strict=True)]}
            log("dev_cloze", arm="F2", loops=T, acc=round(a, 4))
        (run / "devcloze_F2.json").write_text(json.dumps(cres))
    if not (run / "rows_F2.jsonl").exists():
        rows = eval_questions(model, tok, heldout, docs_by_id, arm="F2", loops_list=loops, log=log)
        gr = guard(model, tok, passages, arc, loops=pre["guard"]["loops"])
        (run / "guard_F2.json").write_text(json.dumps(gr))
        log("guard", arm="F2", **{k: v for k, v in gr.items() if k != "arc_per_item_norm"})
        write_rows(run / "rows_F2.jsonl", rows)
        log("arm_end", arm="F2", summary=summarize(rows), gpu=gpu_stats())
    if verdict["success"] and not (run / "rows_F2mask.jsonl").exists():
        att.mask = variants[chosen]
        rows = eval_questions(model, tok, heldout, docs_by_id, arm="F2mask", loops_list=loops, log=log)
        gr = guard(model, tok, passages, arc, loops=pre["guard"]["loops"])
        (run / "guard_F2mask.json").write_text(json.dumps(gr))
        log("guard", arm="F2mask", **{k: v for k, v in gr.items() if k != "arc_per_item_norm"})
        write_rows(run / "rows_F2mask.jsonl", rows)
        log("arm_end", arm="F2mask", summary=summarize(rows), gpu=gpu_stats())
        att.mask = None
    log("done", gpu=gpu_stats())


if __name__ == "__main__":
    main(sys.argv[1])
