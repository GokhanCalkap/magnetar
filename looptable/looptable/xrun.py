"""Training and scoring for the Loopie round: the table arm, the LoRA arm, perplexity per
passage, and the guard (WikiText perplexity, ARC-Easy and MMLU by log-likelihood).

Rules kept here: the model is only called through ``loopie.logits``-style calls with
position ids and no mask, with right padding where lengths differ; every arm is scored with the same passages in
the same order and the same batch layout, so that the routing noise of the 4-bit MoE falls the same way for all.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from looptable import loopie, xtable

DATA = os.environ.get("LOOPTABLE_DATA", os.path.expanduser("~/looptable-data"))
MODEL = os.environ.get("LOOPIE_MODEL", f"{DATA}/models/Loopie-6B-A0.6B-preview")
DDIR = f"{DATA}/data/loopie"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def gpu_state() -> dict:
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=temperature.gpu,clocks.sm",
                                       "--format=csv,noheader,nounits"]).decode().split(",")
        return {"temp_c": float(out[0]), "sm_mhz": float(out[1])}  # WSL's nvidia-smi prints decimals
    except Exception:
        return {}


def other_gpu_users_gb() -> float:
    out = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                                   "--format=csv,noheader,nounits"]).decode()
    me = os.getpid()
    tot = 0.0
    for line in out.strip().splitlines():
        if line.strip():
            pid, mem = line.split(",")
            if int(pid) != me:
                tot += float(mem)
    return tot / 1024


def load(log_fn=log):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = loopie.load_loopie_nf4(MODEL, log=log_fn)
    loopie.patch_attention(True)
    return tok, model


_CANON = {}


def canon_map(tok) -> torch.Tensor:
    path = f"{DATA}/cache/loopie_canon.pt"
    if "c" not in _CANON:
        if os.path.exists(path):
            _CANON["c"] = torch.load(path)
        else:
            _CANON["c"] = xtable.canonical_map(tok)
            torch.save(_CANON["c"], path)
    return _CANON["c"]


# ---------------------------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------------------------


class TrainStream:
    """Batches of B sequences of L tokens, half text and half code, read in order from the start of each stream.
    A run with a budget of N tokens reads the first N/2 tokens of each stream (dev runs read a prefix of the same
    training text as the final runs)."""

    def __init__(self, batch: int = 4, seq: int = 1024):
        assert batch % 2 == 0
        self.text = np.load(f"{DDIR}/train_text.npy", mmap_mode="r")
        self.code = np.load(f"{DDIR}/train_code.npy", mmap_mode="r")
        self.batch, self.seq = batch, seq

    def max_steps(self) -> int:
        h = self.batch // 2
        return min(len(self.text), len(self.code)) // (h * self.seq)

    def get(self, step: int) -> torch.Tensor:
        h, L = self.batch // 2, self.seq
        a = step * h * L
        if a + h * L > min(len(self.text), len(self.code)):
            raise IndexError("training stream exhausted")
        t = np.asarray(self.text[a:a + h * L]).reshape(h, L)
        c = np.asarray(self.code[a:a + h * L]).reshape(h, L)
        return torch.from_numpy(np.concatenate([t, c]).astype(np.int64))


def eval_passages(split: str) -> list[dict]:
    return json.load(open(f"{DDIR}/eval.json"))[split]


# ---------------------------------------------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------------------------------------------


def hidden_states(model, ids: torch.Tensor) -> torch.Tensor:
    pos = torch.arange(ids.shape[1], device=ids.device).unsqueeze(0).expand(ids.shape[0], -1)
    return model.model(input_ids=ids, position_ids=pos, use_cache=False).last_hidden_state


def _ce_sum(lm_head, h, y):
    return F.cross_entropy(lm_head(h).float().flatten(0, 1), y.flatten(), reduction="sum")


def train_loss(model, ids: torch.Tensor, chunk: int = 256) -> torch.Tensor:
    """Mean next-token loss; the output layer and the loss are computed in checkpointed chunks (the fp32 logits
    over 151,936 tokens are never held for the whole batch)."""
    h = hidden_states(model, ids)[:, :-1]
    y = ids[:, 1:]
    tot = 0.0
    for a in range(0, h.shape[1], chunk):
        tot = tot + checkpoint(_ce_sum, model.lm_head, h[:, a:a + chunk], y[:, a:a + chunk], use_reentrant=False)
    return tot / y.numel()


@torch.no_grad()
def passage_nll(model, passages: list[dict], batch: int = 8, chunk: int | None = None, eos: int = 151643):
    """Per passage: (sum of next-token NLL, number of predicted tokens). Fixed order and batch layout.
    The output layer runs on chunks of at most 1,024 (row, position) pairs (fp32 logits of about 0.6 GB)."""
    chunk = chunk or max(16, 1024 // batch)
    out = []
    for b in range(0, len(passages), batch):
        ps = passages[b:b + batch]
        L = max(len(p["ids"]) for p in ps)
        ids = torch.full((len(ps), L), eos, dtype=torch.long)
        for i, p in enumerate(ps):
            ids[i, :len(p["ids"])] = torch.tensor(p["ids"])
        dev = next(model.parameters()).device
        ids = ids.to(dev)
        h = hidden_states(model, ids)[:, :-1]
        y = ids[:, 1:]
        nll = torch.empty(len(ps), L - 1, device=dev)
        for a in range(0, L - 1, chunk):
            lg = model.lm_head(h[:, a:a + chunk]).float()
            nll[:, a:a + chunk] = F.cross_entropy(lg.transpose(1, 2), y[:, a:a + chunk], reduction="none")
        for i, p in enumerate(ps):
            n = len(p["ids"]) - 1
            out.append((float(nll[i, :n].sum()), n))
    return out


def summarize_nll(passages, nll) -> dict:
    res = {}
    for dom in ("text", "code"):
        s = sum(x[0] for p, x in zip(passages, nll) if p["domain"] == dom)
        n = sum(x[1] for p, x in zip(passages, nll) if p["domain"] == dom)
        res[dom] = {"ppl": math.exp(s / n), "tokens": n}
    return res


# ---------------------------------------------------------------------------------------------------------------
# Arms
# ---------------------------------------------------------------------------------------------------------------


def lr_at(step: int, steps: int, warmup_frac: float = 0.02, floor: float = 0.1) -> float:
    """Linear warm-up over the first 2 % of steps, then cosine decay to 10 % (a factor on the peak lr)."""
    w = max(1, int(steps * warmup_frac))
    if step < w:
        return (step + 1) / w
    t = (step - w) / max(1, steps - w)
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * t))


class TableArm:
    """The table: Hasher + TableHead + fp32 master rows on the CPU (row-wise Adagrad, lr = row_lr_mult x lr)."""

    kind = "table"

    def __init__(self, model, canon, rows_log2: int = 18, layer: int = 2, site: str = "layer",
                 gate_bias: float = -4.0, lr: float = 1e-3, row_lr_mult: float = 10.0, seed: int = 0,
                 heads: int = 4, dim: int = 64, master_path: str | None = None):
        self.model = model
        self.cfg = dict(rows_log2=rows_log2, layer=layer, site=site, gate_bias=gate_bias, lr=lr,
                        row_lr_mult=row_lr_mult, seed=seed, heads=heads, dim=dim)
        self.hasher = xtable.Hasher(canon, rows=2 ** rows_log2, heads=heads, seed=seed).to("cuda")
        torch.manual_seed(seed)
        self.head = xtable.TableHead(model.config.hidden_size, self.hasher.n_tables, dim, gate_bias).cuda()
        self.rows = xtable.TrainRows(self.hasher.total_rows, dim, seed=seed + 1, path=master_path)
        self.att = xtable.LoopieTable(model, self.hasher, self.head, layer=layer, site=site, rows_fn=self._rows_fn)
        self.opt = torch.optim.AdamW(self.head.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
        self.lr = lr
        self.leaf = self.uniq = None
        self.eval_store = None

    def _rows_fn(self, idx_cpu, idx_dev):
        if self.eval_store is not None:
            return self.eval_store.fetch(idx_cpu, idx_dev)
        uniq, inv = torch.unique(idx_cpu, return_inverse=True)
        leaf = self.rows.gather(uniq).to("cuda", non_blocking=False).requires_grad_(torch.is_grad_enabled())
        self.leaf, self.uniq = leaf, uniq
        return leaf[inv.to("cuda")]

    def trainable(self):
        return list(self.head.parameters())

    def step(self, factor: float) -> dict:
        info = {}
        if self.leaf is not None and self.leaf.grad is not None:
            self.rows.adagrad(self.uniq, self.leaf.grad.cpu(), lr=self.lr * self.cfg["row_lr_mult"] * factor)
            info["rows_touched"] = int(self.uniq.numel())
        for g in self.opt.param_groups:
            g["lr"] = self.lr * factor
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        self.leaf = self.uniq = None
        info["gate_bias"] = float(self.head.gate_bias)
        return info

    def begin_eval(self, store: str = "auto"):
        rows = self.rows.bf16()
        if store == "auto":
            store = "vram" if rows.numel() * 2 < 1.6e9 else "ram"
        self.eval_store = xtable.GPUStore(rows) if store == "vram" else xtable.RAMStore(rows)
        self.att.need_cpu_idx = store != "vram"

    def end_eval(self):
        self.eval_store = None
        self.att.need_cpu_idx = True

    def set_enabled(self, on: bool):
        self.att.enabled = on

    def save(self, d: str):
        os.makedirs(d, exist_ok=True)
        torch.save({"head": self.head.state_dict(), "hasher": self.hasher.state(), "cfg": self.cfg},
                   f"{d}/table_head.pt")
        self.rows.save(f"{d}/table_rows_fp32.npy")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base = base
        self.a = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
        self.b = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))
        self.scale = alpha / rank
        self.enabled = True

    def forward(self, x):
        y = self.base(x)
        if not self.enabled:
            return y
        return y + ((x.float() @ self.a.t()) @ self.b.t() * self.scale).to(y.dtype)


class LoRAArm:
    """LoRA on the attention projections (q, k, v, o) of every layer (the experts are 4-bit and fused)."""

    kind = "lora"

    def __init__(self, model, rank: int = 16, alpha: float | None = None, lr: float = 1e-4, seed: int = 0):
        self.model = model
        alpha = alpha if alpha is not None else rank
        self.cfg = dict(rank=rank, alpha=alpha, lr=lr, seed=seed)
        torch.manual_seed(seed)
        self.mods = []
        for layer in model.model.layers:
            at = layer.self_attn
            for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                m = LoRALinear(getattr(at, name), rank, alpha)
                setattr(at, name, m)
                self.mods.append(m)
        self.opt = torch.optim.AdamW(self.trainable(), lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
        self.lr = lr

    def trainable(self):
        return [p for m in self.mods for p in (m.a, m.b)]

    def step(self, factor: float) -> dict:
        for g in self.opt.param_groups:
            g["lr"] = self.lr * factor
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        return {}

    def begin_eval(self, store="auto"):
        pass

    def end_eval(self):
        pass

    def set_enabled(self, on: bool):
        for m in self.mods:
            m.enabled = on

    def save(self, d: str):
        os.makedirs(d, exist_ok=True)
        torch.save({"a": [m.a.detach().cpu() for m in self.mods], "b": [m.b.detach().cpu() for m in self.mods],
                    "cfg": self.cfg}, f"{d}/lora.pt")


# ---------------------------------------------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------------------------------------------


def train(model, arm, stream: TrainStream, tokens: int, out_dir: str, log_every: int = 25,
          deadline: float | None = None) -> dict:
    """Train `arm` on the first `tokens` tokens of the stream. Returns a record with the loss curve and timing."""
    steps = tokens // (stream.batch * stream.seq)
    if steps > stream.max_steps():
        raise ValueError(f"{steps} steps > {stream.max_steps()} available")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    rec = {"steps": steps, "tokens": steps * stream.batch * stream.seq, "batch": stream.batch, "seq": stream.seq,
           "curve": [], "gpu": []}
    t0 = time.time()
    run_loss, run_n = 0.0, 0
    torch.cuda.reset_peak_memory_stats()
    for s in range(steps):
        ids = stream.get(s).cuda()
        loss = train_loss(model, ids)
        loss.backward()
        info = arm.step(lr_at(s, steps))
        run_loss += float(loss)
        run_n += 1
        if (s + 1) % log_every == 0 or s == steps - 1:
            el = time.time() - t0
            g = gpu_state()
            point = {"step": s + 1, "loss": run_loss / run_n, "tok_per_s": (s + 1) * stream.batch * stream.seq / el,
                     "elapsed_s": round(el), **info, **g}
            rec["curve"].append(point)
            log(json.dumps(point))
            run_loss, run_n = 0.0, 0
            if g.get("temp_c", 0) >= 93:
                log("GPU above 93 C; pausing 60 s")
                time.sleep(60)
        if deadline is not None and time.time() > deadline:
            rec["stopped_at_deadline"] = s + 1
            log("deadline reached; stopping training")
            break
    model.eval()
    model.gradient_checkpointing_disable()
    rec["train_s"] = round(time.time() - t0)
    rec["peak_gb"] = torch.cuda.max_memory_allocated() / 1e9
    return rec


# ---------------------------------------------------------------------------------------------------------------
# Guard
# ---------------------------------------------------------------------------------------------------------------


@torch.no_grad()
def choice_loglik(model, tok, items, batch: int = 8, eos: int = 151643):
    """Multiple choice by log-likelihood: for every item, the summed and the length-normalised log-probability of
    each choice's continuation after its context; returns per-item predictions (raw, normalised)."""
    seqs = []
    for it in items:
        ctx = tok(it["context"], add_special_tokens=False).input_ids
        for c in it["continuations"]:
            cont = tok(c, add_special_tokens=False).input_ids
            seqs.append((ctx, cont))
    scores = []
    for b in range(0, len(seqs), batch):
        part = seqs[b:b + batch]
        L = max(len(a) + len(c) for a, c in part)
        ids = torch.full((len(part), L), eos, dtype=torch.long)
        for i, (a, c) in enumerate(part):
            ids[i, :len(a) + len(c)] = torch.tensor(a + c)
        dev = next(model.parameters()).device
        ids = ids.to(dev)
        h = hidden_states(model, ids)  # the output layer only at the continuation's positions (memory)
        for i, (a, c) in enumerate(part):
            pos = torch.arange(len(a) - 1, len(a) + len(c) - 1, device=dev)
            lg = model.lm_head(h[i, pos]).float().log_softmax(-1)
            lp = lg[torch.arange(len(c), device=dev), ids[i, pos + 1]].sum().item()
            scores.append((lp, lp / len(c)))
    out, k = [], 0
    for it in items:
        n = len(it["continuations"])
        s = scores[k:k + n]
        k += n
        out.append({"raw": int(np.argmax([x[0] for x in s])), "norm": int(np.argmax([x[1] for x in s])),
                    "gold": it["gold"]})
    return out


def arc_items(arc):
    items = []
    for a in arc:  # the first round's ARC-Easy format (looptable/experiment.py, arc_accuracy)
        labels = list(a["choices"]["label"])
        items.append({"context": f"Question: {a['question']}\nAnswer:",
                      "continuations": [" " + t for t in a["choices"]["text"]], "gold": labels.index(a["answerKey"])})
    return items


def mmlu_items(mmlu):
    items = []
    for m in mmlu:
        opts = "\n".join(f"{l}. {c}" for l, c in zip("ABCD", m["choices"]))
        subj = m["subject"].replace("_", " ")
        ctx = f"The following is a multiple choice question about {subj}.\n\n{m['question']}\n{opts}\nAnswer:"
        items.append({"context": ctx, "continuations": [" A", " B", " C", " D"], "gold": m["answer"]})
    return items


def guard(model, tok, n_wiki: int = 200) -> dict:
    g = json.load(open(f"{DATA}/data/guard_s0.json"))
    wiki = [{"domain": "text", "ids": tok(p, add_special_tokens=False).input_ids[:1024]} for p in g["wikitext_passages"][:n_wiki]]
    wnll = passage_nll(model, wiki)
    arc = choice_loglik(model, tok, arc_items(g["arc_easy"]))
    mm = choice_loglik(model, tok, mmlu_items(json.load(open(f"{DDIR}/mmlu500.json"))), batch=8)
    return {
        "wikitext_nll": wnll,
        "wikitext_ppl": math.exp(sum(x[0] for x in wnll) / sum(x[1] for x in wnll)),
        "arc": arc, "arc_norm_acc": float(np.mean([x["norm"] == x["gold"] for x in arc])),
        "arc_raw_acc": float(np.mean([x["raw"] == x["gold"] for x in arc])),
        "mmlu": mm, "mmlu_acc": float(np.mean([x["raw"] == x["gold"] for x in mm])),
    }
