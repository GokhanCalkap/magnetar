"""Training (table or LoRA on a frozen Ouro), evaluation of the four arms, the guard, and statistics."""

from __future__ import annotations

import json
import math
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from looptable.data import build_prompt, exact_match
from looptable.generate import continuation_logprobs, greedy_generate
from looptable.ouro import DATA_DIR, set_loops
from looptable.table import NgramTable, TableAttachment, canonical_map

# ---- small utilities -------------------------------------------------------------------------------------------


def gpu_stats() -> dict:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu,clocks.sm,memory.used,utilization.gpu",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout.strip()
        t, c, m, u = [x.strip() for x in out.split(",")]
        return {"temp_c": float(t), "sm_clock_mhz": float(c), "mem_used_mib": float(m), "util": float(u)}
    except Exception:
        return {}


def git_state(repo: Path) -> dict:
    def run(*a):
        return subprocess.run(["git", *a], cwd=repo, capture_output=True, text=True).stdout.strip()
    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain"))}


class Logger:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, event: str, **kw):
        rec = {"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "event": event, **kw}
        line = json.dumps(rec)
        print(line, flush=True)
        with open(self.path, "a") as f:
            f.write(line + "\n")


# ---- arms ------------------------------------------------------------------------------------------------------


def attach_table(model, tok, cfg: dict) -> TableAttachment:
    canon = canonical_map(tok)
    table = NgramTable(canon, hidden=model.config.hidden_size, orders=tuple(cfg.get("orders", (2, 3))),
                       heads=cfg.get("heads", 4), rows=cfg.get("rows", 2**18), dim=cfg.get("dim", 64),
                       seed=cfg.get("seed", 0)).to(model.device)
    return TableAttachment(model, table, layer=cfg.get("layer", 2),
                           first_loop_only=cfg.get("first_loop_only", False))


def attach_lora(model, cfg: dict):
    from peft import LoraConfig, get_peft_model
    lc = LoraConfig(r=cfg.get("rank", 32), lora_alpha=cfg.get("alpha", 32), lora_dropout=0.0, bias="none",
                    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    torch.manual_seed(cfg.get("seed", 0))
    return get_peft_model(model, lc)


def trainable_params(module) -> list:
    return [p for p in module.parameters() if p.requires_grad]


# ---- training --------------------------------------------------------------------------------------------------


def tokenize_docs(tok, docs):
    return [tok(d["text"], add_special_tokens=False).input_ids + [tok.eos_token_id] for d in docs]


def make_batches(seqs, batch_size, rng):
    order = list(range(len(seqs)))
    rng.shuffle(order)
    # sort inside chunks of 8 batches by length to cut padding, then shuffle the batches
    chunk = batch_size * 8
    batches = []
    for s in range(0, len(order), chunk):
        part = sorted(order[s:s + chunk], key=lambda i: len(seqs[i]))
        batches += [part[i:i + batch_size] for i in range(0, len(part), batch_size)]
    rng.shuffle(batches)
    return batches


def lm_loss(model, ids, mask):
    logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
    logits = logits[:, :-1].float()
    tgt = ids[:, 1:].masked_fill(mask[:, 1:] == 0, -100)
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), ignore_index=-100)


def train(model, tok, params, docs, *, epochs, lr, batch_size, log: Logger, max_minutes=None, seed=0,
          warmup_frac=0.05, eval_fn=None, eval_every_epochs=None, pad_id=0, weight_decay=0.0, eval_at_end=True,
          loop_choices=None, loop_seed=None):
    """Next-token training of `params` (everything else frozen). Returns a summary dict.

    loop_choices (follow-up F2): if given, every step draws its loop count uniformly from it with its own generator
    (seeded by loop_seed), so the batch order stays the same as without it; the model is left at 4 loops.
    """
    seqs = tokenize_docs(tok, docs)
    rng = random.Random(seed)
    loop_rng = random.Random(seed + 1000 if loop_seed is None else loop_seed)
    loop_counts = {}
    torch.manual_seed(seed)
    steps_per_epoch = math.ceil(len(seqs) / batch_size)
    total = steps_per_epoch * epochs
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, betas=(0.9, 0.95))
    warm = max(1, int(total * warmup_frac))

    def lr_at(step):
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    n_tokens = sum(len(s) for s in seqs)
    log("train_start", docs=len(seqs), tokens=n_tokens, epochs=epochs, steps=total, lr=lr,
        batch_size=batch_size, n_params=sum(p.numel() for p in params), gpu=gpu_stats())
    t0 = time.time()
    step = 0
    stopped_early = False
    history = []
    torch.cuda.reset_peak_memory_stats()
    for ep in range(epochs):
        ep_loss, ep_n = 0.0, 0
        for b in make_batches(seqs, batch_size, rng):
            L = max(len(seqs[i]) for i in b)
            ids = torch.full((len(b), L), pad_id, dtype=torch.long)
            mask = torch.zeros((len(b), L), dtype=torch.long)
            for r, i in enumerate(b):
                ids[r, :len(seqs[i])] = torch.tensor(seqs[i])
                mask[r, :len(seqs[i])] = 1
            ids, mask = ids.cuda(), mask.cuda()
            if loop_choices:
                T = loop_rng.choice(list(loop_choices))
                set_loops(model, T)
                loop_counts[T] = loop_counts.get(T, 0) + 1
            loss = lm_loss(model, ids, mask)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            step += 1
            ep_loss += float(loss) * len(b)
            ep_n += len(b)
            if step % 25 == 0:
                log("train_step", step=step, epoch=ep, loss=round(float(loss), 4),
                    minutes=round((time.time() - t0) / 60, 2), gpu=gpu_stats())
            if max_minutes and (time.time() - t0) / 60 > max_minutes:
                stopped_early = True
                break
        rec = {"epoch": ep, "loss": round(ep_loss / max(ep_n, 1), 4), "minutes": round((time.time() - t0) / 60, 2)}
        last = ep == epochs - 1 or stopped_early
        if eval_fn is not None and eval_every_epochs and (((ep + 1) % eval_every_epochs == 0 and not last)
                                                          or (last and eval_at_end)):
            model.eval()
            rec["eval"] = eval_fn()
            model.train()
        history.append(rec)
        log("train_epoch", **rec, gpu=gpu_stats())
        if stopped_early:
            break
    model.eval()
    model.gradient_checkpointing_disable()
    if loop_choices:
        set_loops(model, 4)
    summary = {"steps": step, "epochs_done": len(history), "stopped_early": stopped_early,
               "minutes": round((time.time() - t0) / 60, 2), "tokens_per_epoch": n_tokens,
               "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2), "history": history}
    if loop_choices:
        summary["loop_counts"] = {str(k): v for k, v in sorted(loop_counts.items())}
    log("train_end", **{k: v for k, v in summary.items() if k != "history"}, gpu=gpu_stats())
    return summary


# ---- evaluation ------------------------------------------------------------------------------------------------


def make_prompts(questions, docs_by_id, with_context: bool):
    out = []
    for q in questions:
        ctx = [docs_by_id[d] for d in q["support"]] if with_context else None
        out.append(build_prompt(q["question"], ctx))
    return out


def eval_questions(model, tok, questions, docs_by_id, *, arm, loops_list, batch_size=64, log=None,
                   max_new_tokens=16):
    rows = []
    with_ctx = arm == "A1"
    prompts = make_prompts(questions, docs_by_id, with_ctx)
    n_prompt_tokens = [len(tok(p, add_special_tokens=False).input_ids) for p in prompts]
    for loops in loops_list:
        set_loops(model, loops)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t = time.time()
        preds = greedy_generate(model, tok, prompts, max_new_tokens=max_new_tokens, batch_size=batch_size)
        torch.cuda.synchronize()
        dt = time.time() - t
        acc = 0
        for q, p, n in zip(questions, preds, n_prompt_tokens, strict=True):
            c = exact_match(p, q["gold"])
            acc += c
            rows.append({"qid": q["qid"], "arm": arm, "loops": loops, "attr": q["attr"], "hop": q["hop"],
                         "pred": p, "gold": q["gold"], "correct": int(c), "prompt_tokens": n})
        if log:
            log("eval_loops", arm=arm, loops=loops, n=len(questions), acc=round(acc / len(questions), 4),
                seconds=round(dt, 1), peak_mem_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                reserved_gb=round(torch.cuda.memory_reserved() / 2**30, 2),
                gpu=gpu_stats())
    set_loops(model, 4)
    return rows


def eval_cloze(model, tok, items, loops=4, batch_size=48):
    set_loops(model, loops)
    preds = greedy_generate(model, tok, [it["prefix"] for it in items], max_new_tokens=12,
                            batch_size=batch_size)
    hits = [int(p.strip().lower().startswith(it["gold"].lower())) for p, it in zip(preds, items, strict=True)]
    set_loops(model, 4)
    return float(np.mean(hits)), preds


def summarize(rows, key=("arm", "loops", "hop")):
    out = {}
    for r in rows:
        k = tuple(r[x] for x in key)
        out.setdefault(k, []).append(r["correct"])
    return {"|".join(map(str, k)): {"n": len(v), "acc": round(float(np.mean(v)), 4)} for k, v in sorted(out.items())}


# ---- guard -----------------------------------------------------------------------------------------------------


def _hf_parquet(repo, filename):
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo_id=repo, filename=filename, repo_type="dataset",
                           cache_dir=str(DATA_DIR / "cache" / "hf"))


def load_guard_data(n_wiki=200, n_arc=500, seed=0):
    import pyarrow.parquet as pq
    wiki = pq.read_table(_hf_parquet("Salesforce/wikitext", "wikitext-103-raw-v1/test-00000-of-00001.parquet"))
    lines = [t for t in wiki.column("text").to_pylist()]
    # passages: paragraphs (non-heading lines) of at least 400 characters
    paras = [t.strip() for t in lines if len(t.strip()) >= 400 and not t.strip().startswith("=")]
    rng = random.Random(seed)
    passages = rng.sample(paras, n_wiki)
    arc = pq.read_table(_hf_parquet("allenai/ai2_arc", "ARC-Easy/test-00000-of-00001.parquet")).to_pylist()
    arc = random.Random(seed + 1).sample(arc, n_arc)
    return passages, arc


@torch.no_grad()
def perplexity(model, tok, passages, max_tokens=256, batch_size=8):
    tok.padding_side = "right"
    nll, n = 0.0, 0
    for s in range(0, len(passages), batch_size):
        enc = tok(passages[s:s + batch_size], return_tensors="pt", padding=True, truncation=True,
                  max_length=max_tokens, add_special_tokens=False)
        ids, mask = enc.input_ids.cuda(), enc.attention_mask.cuda()
        logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits[:, :-1].float()
        tgt = ids[:, 1:].masked_fill(mask[:, 1:] == 0, -100)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), ignore_index=-100,
                               reduction="sum")
        nll += float(loss)
        n += int((tgt != -100).sum())
    return math.exp(nll / n)


def arc_accuracy(model, tok, arc_items, batch_size=16):
    ctxs, conts, owners = [], [], []
    for qi, it in enumerate(arc_items):
        ctx = f"Question: {it['question']}\nAnswer:"
        for lab, txt in zip(it["choices"]["label"], it["choices"]["text"], strict=True):
            ctxs.append(ctx)
            conts.append(" " + txt)
            owners.append((qi, lab, len(txt)))
    scores = continuation_logprobs(model, tok, ctxs, conts, batch_size=batch_size)
    best, best_norm = {}, {}
    for (qi, lab, ln), sc in zip(owners, scores, strict=True):
        if qi not in best or sc > best[qi][0]:
            best[qi] = (sc, lab)
        sn = sc / max(ln, 1)
        if qi not in best_norm or sn > best_norm[qi][0]:
            best_norm[qi] = (sn, lab)
    acc = np.mean([best[i][1] == it["answerKey"] for i, it in enumerate(arc_items)])
    acc_norm = np.mean([best_norm[i][1] == it["answerKey"] for i, it in enumerate(arc_items)])
    per_item = [int(best_norm[i][1] == it["answerKey"]) for i, it in enumerate(arc_items)]
    return float(acc), float(acc_norm), per_item


def guard(model, tok, passages, arc_items, loops=4):
    set_loops(model, loops)
    ppl = perplexity(model, tok, passages)
    acc, acc_norm, per_item = arc_accuracy(model, tok, arc_items)
    return {"loops": loops, "wikitext_ppl": round(ppl, 4), "arc_easy_acc": round(acc, 4),
            "arc_easy_acc_norm": round(acc_norm, 4), "arc_per_item_norm": per_item}


# ---- statistics ------------------------------------------------------------------------------------------------


def bootstrap_mean(x, n=5000, seed=0):
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    means = x[idx].mean(axis=1)
    return float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_diff(a, b, n=5000, seed=0):
    """Mean of a - b over the same items with a 95 % bootstrap interval."""
    return bootstrap_mean(np.asarray(a, float) - np.asarray(b, float), n=n, seed=seed)


def diff_of_diffs(a_hi, a_lo, b_hi, b_lo, n=5000, seed=0):
    """(a_hi - a_lo) - (b_hi - b_lo) on the same items (H3)."""
    d = (np.asarray(a_hi, float) - np.asarray(a_lo, float)) - (np.asarray(b_hi, float) - np.asarray(b_lo, float))
    return bootstrap_mean(d, n=n, seed=seed)
