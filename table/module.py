"""The table attached to a frozen Inkling 2 loop model in PyTorch.

Parts:
  - `TrainRows`: the rows, an fp32 master copy on the CPU with row-wise Adagrad. Adapted from LoopTable's
    `looptable/xtable.py` (TrainRows, init_rows; same author group, sibling repository). Rows are rounded to bf16
    before every use, so a table trained here behaves the same when it is stored as bf16 in a GGUF.
  - `TableHead`: the read path. The 12 rows of a position are concatenated (12 x 64 = 768 values) and projected to
    a key and a value; gate = sigmoid(rmsnorm(h) . rmsnorm(key) / sqrt(hidden) + b), b starting at -4 (nearly
    closed); u = gate * value; a causal depthwise convolution of kernel 4 over u (initialised to the identity: only
    the current position's tap is 1); the result is added to the hidden state. The value projection starts at zero,
    so an untrained table changes nothing.
  - `Table`: attaches rows, hasher and head to a model with two hooks: one on the text model's forward to see the
    token ids, one on a decoder layer's output to add the table's contribution (main site: layer 5, the loop entry,
    which every pass restarts from; llama.cpp's `prelude` tensor in src/models/inkling2-loop.cpp). In streaming mode
    (`Table.reset(streaming=True)`) it keeps the previous tokens and the convolution state between calls, as a
    KV-cached decode needs.
  - `add_reader_lora`: rank-8 LoRA on the attention projections of chosen layers, base weights frozen.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .hasher import DEAD, Hasher


# --------------------------------------------------------------------------------------------------------------------
# rows (adapted from LoopTable looptable/xtable.py)

def init_rows(n_rows: int, dim: int, seed: int, std: float = 0.02, chunk: int = 1 << 20) -> torch.Tensor:
    """N(0, std) rows in fp32, generated in chunks with a seeded generator."""
    g = torch.Generator().manual_seed(seed)
    out = torch.empty(n_rows, dim, dtype=torch.float32)
    for a in range(0, n_rows, chunk):
        b = min(n_rows, a + chunk)
        out[a:b].normal_(0.0, std, generator=g)
    return out


class TrainRows:
    """fp32 master rows on the CPU with row-wise Adagrad (one accumulator per row). `allowed` (bool [n_rows] or None):
    rows outside it are exactly zero and never updated."""

    def __init__(self, n_rows: int, dim: int, seed: int = 0, rows: torch.Tensor | None = None,
                 acc: torch.Tensor | None = None, allowed: torch.Tensor | None = None):
        self.n_rows, self.dim = n_rows, dim
        self.rows = rows if rows is not None else init_rows(n_rows, dim, seed)
        self.acc = acc if acc is not None else torch.zeros(n_rows, dtype=torch.float32)
        assert self.rows.shape == (n_rows, dim) and self.acc.shape == (n_rows,)
        self.allowed = None
        if allowed is not None:
            self.set_allowed(allowed)

    def set_allowed(self, allowed: torch.Tensor) -> None:
        allowed = torch.as_tensor(allowed, dtype=torch.bool)
        assert allowed.shape == (self.n_rows,)
        self.allowed = allowed
        self.rows[~allowed] = 0.0

    def gather(self, uniq: torch.Tensor) -> torch.Tensor:
        return self.rows.index_select(0, uniq)

    @torch.no_grad()
    def adagrad(self, uniq: torch.Tensor, grad: torch.Tensor, lr: float, eps: float = 1e-8) -> None:
        g = grad.float().cpu()
        uniq = uniq.cpu()
        if self.allowed is not None:
            keep = self.allowed.index_select(0, uniq)
            uniq, g = uniq[keep], g[keep]
            if uniq.numel() == 0:
                return
        acc = self.acc.index_select(0, uniq) + g.pow(2).mean(1)
        self.acc.index_copy_(0, uniq, acc)
        self.rows.index_add_(0, uniq, -g * (lr / (acc.sqrt() + eps)).unsqueeze(1))


# --------------------------------------------------------------------------------------------------------------------
# read path

class RMSNorm(nn.Module):
    def __init__(self, n: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(n))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class TableHead(nn.Module):
    def __init__(self, hidden: int, n_cols: int, dim: int = 64, gate_bias: float = -4.0, conv_kernel: int = 4):
        super().__init__()
        self.hidden, self.n_cols, self.dim, self.kernel = hidden, n_cols, dim, conv_kernel
        cat = n_cols * dim
        self.key = nn.Linear(cat, hidden, bias=False)
        self.value = nn.Linear(cat, hidden, bias=False)
        nn.init.zeros_(self.value.weight)
        self.qnorm = RMSNorm(hidden)
        self.knorm = RMSNorm(hidden)
        self.gate_bias = nn.Parameter(torch.tensor(float(gate_bias)))
        conv = torch.zeros(hidden, conv_kernel)
        conv[:, -1] = 1.0                                   # identity: the current position only
        self.conv = nn.Parameter(conv)
        self.round_bf16 = True                              # off only for finite-difference gradient checks

    def forward(self, h: torch.Tensor, rows: torch.Tensor, conv_state: torch.Tensor | None = None):
        """h [B, S, H]; rows [B, S, n_cols, dim] (any float type; rounded to bf16 here); conv_state [B, K-1, H] or
        None (sequence start). Returns (delta [B, S, H] in h's dtype, new conv_state, gate [B, S, 1])."""
        e = (rows.to(torch.bfloat16).to(torch.float32) if self.round_bf16 else rows).flatten(-2)
        k = self.knorm(self.key(e))
        v = self.value(e)
        q = self.qnorm(h.to(torch.promote_types(h.dtype, torch.float32)))   # at least fp32, never lower
        gate = torch.sigmoid((q * k).sum(-1, keepdim=True) / math.sqrt(self.hidden) + self.gate_bias)
        u = gate * v
        B, S, H = u.shape
        if conv_state is None:
            conv_state = u.new_zeros(B, self.kernel - 1, H)
        x = torch.cat([conv_state, u], dim=1)               # [B, K-1+S, H]
        y = sum(self.conv[:, j] * x[:, j:j + S] for j in range(self.kernel))
        return y.to(h.dtype), x[:, S:], gate


# --------------------------------------------------------------------------------------------------------------------
# attaching to the model

class Table:
    def __init__(self, model, hasher: Hasher, rows: TrainRows, head: TableHead, layer: int = 5):
        tm = model.model                                     # Inkling2LoopForCausalLM.model (the text model)
        if layer >= tm.config.loop_layer_index_start:
            raise NotImplementedError("sites inside the loop (one call per pass) are not implemented yet")
        self.model, self.hasher, self.rows, self.head, self.layer = model, hasher, rows, head, layer
        null = getattr(hasher, "null_row", None)
        if null is not None:                                 # the K-path null row is always zero and never trained
            allowed = rows.allowed.clone() if rows.allowed is not None else torch.ones(rows.n_rows, dtype=torch.bool)
            allowed[null] = False
            rows.set_allowed(allowed)
        self.streaming = False
        self.prev = None                                     # [B, N-1] previous tokens (streaming)
        self.conv_state = None
        self._tokens = None
        self.last = None                                     # (uniq, rows_u) of the last call, for the row update
        self._h1 = tm.register_forward_pre_hook(self._see_tokens, with_kwargs=True)
        self._h2 = tm.layers[layer].register_forward_hook(self._add)

    def reset(self, streaming: bool = False):
        self.streaming, self.prev, self.conv_state = streaming, None, None

    def remove(self):
        self._h1.remove(); self._h2.remove()

    def _see_tokens(self, module, args, kwargs):
        ids = kwargs.get("input_ids", args[0] if args else None)
        if ids is None:
            raise ValueError("the table needs input_ids")
        self._tokens = ids.detach().cpu().numpy().astype(np.int64)

    def row_ids(self, tokens: np.ndarray) -> np.ndarray:
        return self.hasher.ids(tokens, self.prev if self.streaming else None)

    def _add(self, module, args, output):
        h = output[0] if isinstance(output, tuple) else output
        tokens = self._tokens
        ids = torch.from_numpy(self.row_ids(tokens))                       # [B, S, n_cols]
        uniq, inv = torch.unique(ids.reshape(-1), return_inverse=True)
        rows_u = self.rows.gather(uniq).to(h.device)
        if torch.is_grad_enabled() and self.head.training:
            rows_u.requires_grad_(True)
        rows = rows_u[inv.to(h.device)].reshape(*ids.shape, -1)
        delta, state, _ = self.head(h, rows, self.conv_state if self.streaming else None)
        self.last = (uniq, rows_u)
        if self.streaming:
            n_prev = getattr(self.hasher, "n_prev", self.hasher.max_ngram - 1)
            prev = self.prev if self.prev is not None else np.full((tokens.shape[0], n_prev), DEAD, np.int64)
            self.prev = np.concatenate([prev, tokens], axis=1)[:, -n_prev:]
            self.conv_state = state.detach()
        out = h + delta
        return (out,) + tuple(output[1:]) if isinstance(output, tuple) else out

    def apply(self, h: torch.Tensor, tokens: np.ndarray, on: torch.Tensor | None = None) -> torch.Tensor:
        """h + the table's contribution, without hooks (table/fastfwd.py calls this at the loop entry); sequence
        start (no streaming state). Keeps (uniq, rows_u) for step_rows like the hook path. on: bool [B] or None;
        sequences with on = False get h back unchanged, bit for bit (table dropout)."""
        ids = torch.from_numpy(self.hasher.ids(tokens, None))
        uniq, inv = torch.unique(ids.reshape(-1), return_inverse=True)
        rows_u = self.rows.gather(uniq).to(h.device)
        if torch.is_grad_enabled() and self.head.training:
            rows_u.requires_grad_(True)
        rows = rows_u[inv.to(h.device)].reshape(*ids.shape, -1)
        delta, _, _ = self.head(h, rows, None)
        self.last = (uniq, rows_u)
        if on is None:
            return h + delta
        return torch.where(on.to(h.device)[:, None, None], h + delta, h)

    def step_rows(self, lr: float):
        """Row-wise Adagrad on the rows touched by the last forward pass (call after backward)."""
        uniq, rows_u = self.last
        if rows_u.grad is not None:
            self.rows.adagrad(uniq, rows_u.grad, lr)

    # ---- save / load ----
    def save(self, path: str, lora: dict | None = None):
        os.makedirs(path, exist_ok=True)
        self.hasher.save(os.path.join(path, "hasher.json"))
        np.save(os.path.join(path, "rows.npy"), self.rows.rows.numpy())
        np.save(os.path.join(path, "rows_acc.npy"), self.rows.acc.numpy())
        if self.rows.allowed is not None:
            np.save(os.path.join(path, "rows_allowed.npy"), self.rows.allowed.numpy())
        torch.save(self.head.state_dict(), os.path.join(path, "head.pt"))
        meta = {"layer": self.layer, "hidden": self.head.hidden, "n_cols": self.head.n_cols, "dim": self.head.dim,
                "conv_kernel": self.head.kernel}
        if lora is not None:
            torch.save(lora_state_dict(self.model), os.path.join(path, "lora.pt"))
            meta["lora"] = lora
        json.dump(meta, open(os.path.join(path, "meta.json"), "w"), indent=1)

    @classmethod
    def load(cls, model, path: str, device="cpu"):
        meta = json.load(open(os.path.join(path, "meta.json")))
        hasher = Hasher.load(os.path.join(path, "hasher.json"))
        rows_np = np.load(os.path.join(path, "rows.npy"))
        al = os.path.join(path, "rows_allowed.npy")
        rows = TrainRows(rows_np.shape[0], rows_np.shape[1], rows=torch.from_numpy(rows_np),
                         acc=torch.from_numpy(np.load(os.path.join(path, "rows_acc.npy"))),
                         allowed=torch.from_numpy(np.load(al)) if os.path.exists(al) else None)
        head = TableHead(meta["hidden"], meta["n_cols"], meta["dim"], conv_kernel=meta["conv_kernel"]).to(device)
        head.load_state_dict(torch.load(os.path.join(path, "head.pt"), map_location=device))
        if "lora" in meta:
            add_reader_lora(model, **meta["lora"])
            model.load_state_dict(torch.load(os.path.join(path, "lora.pt"), map_location=device), strict=False)
        return cls(model, hasher, rows, head, meta["layer"])


# --------------------------------------------------------------------------------------------------------------------
# reader LoRA

class LoRALinear(nn.Module):
    """y = base(x) + (alpha / r) * B(A(x)); B starts at zero. Names follow PEFT (base_layer, lora_A, lora_B)."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base_layer = base
        self.lora_A = nn.Linear(base.in_features, r, bias=False, dtype=torch.float32, device=base.weight.device)
        self.lora_B = nn.Linear(r, base.out_features, bias=False, dtype=torch.float32, device=base.weight.device)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)
        self.scaling = alpha / r

    def forward(self, x):
        return self.base_layer(x) + (self.lora_B(self.lora_A(x.float())) * self.scaling).to(x.dtype)


LORA_TARGETS = ("self_attn.q_proj.linear", "self_attn.k_proj.linear", "self_attn.v_proj.linear",
                "self_attn.o_proj.linear")


def add_reader_lora(model, layers=(6, 7, 8, 9, 10, 11), targets=LORA_TARGETS, r: int = 8, alpha: float = 16.0):
    for il in layers:
        layer = model.model.layers[il]
        for t in targets:
            parent_name, child = t.rsplit(".", 1)
            parent = layer.get_submodule(parent_name)
            base = getattr(parent, child)
            if isinstance(base, LoRALinear):
                continue
            setattr(parent, child, LoRALinear(base, r, alpha))


def lora_state_dict(model) -> dict:
    return {k: v for k, v in model.state_dict().items() if ".lora_A." in k or ".lora_B." in k}


def freeze_base(model):
    for n, p in model.named_parameters():
        p.requires_grad_(".lora_A." in n or ".lora_B." in n)
