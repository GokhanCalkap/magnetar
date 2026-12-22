"""The external n-gram table for one frozen model: Loopie-6B-A0.6B in 4 bits.

Same hashing as ``looptable.table.NgramTable`` (Engram-style: canonical token ids, suffix 2- and 3-grams, several
multiplicative-XOR hash heads per order, one prime-sized table per head), with three changes the first round taught
(see ARTICLE.md):

1. **The rows live outside the model.** ``Hasher`` turns token ids into row ids; a row store returns the rows. For
   training the master copy is fp32 on the CPU (``TrainRows``, in RAM or memory-mapped from a file) and only the
   rows a batch touches are copied to the GPU and updated (row-wise Adagrad: one accumulator per row, so optimizer
   state stays small); for use, the rows are bf16 in VRAM (``GPUStore``), in pinned RAM (``RAMStore``) or in a file
   on the SSD (``FileStore``). Rows are always rounded to bf16 before use, in training too, so the trained table
   behaves the same from every store.
2. **The gate starts closed:** gate = sigmoid(q . k / sqrt(H) + b), with a learned bias b that starts negative.
   The output projection starts at zero, as before, so the untrained table leaves the model exactly unchanged.
3. **Two places to inject on Loopie**, whose decoder layers run twice in place: ``site="layer"`` adds the table's
   output to the residual stream once, after both passes of layer L; ``site="moe"`` adds it to the MoE block's
   output on both passes of layer L (the query is the MoE block's input).
No depthwise convolution after the gate (as in the first round).
"""

from __future__ import annotations

import math
import os
import random
import threading

import numpy as np
import torch
from torch import nn

from looptable.table import RMSNorm, canonical_map, distinct_primes_below  # noqa: F401  (canonical_map re-exported)


class Hasher:
    """Token ids -> global row ids (B, S, n_tables). Pure function of the token context."""

    def __init__(self, canon: torch.Tensor, orders=(2, 3), heads: int = 4, rows: int = 2**18, seed: int = 0):
        self.orders = tuple(orders)
        self.heads = heads
        self.rows = rows
        self.seed = seed
        self.canon = canon.clone().long()
        n_tables = len(self.orders) * heads
        self.primes = torch.tensor(distinct_primes_below(rows, n_tables), dtype=torch.long)
        self.offsets = torch.cat([torch.zeros(1, dtype=torch.long), torch.cumsum(self.primes, 0)[:-1]])
        rng = random.Random(seed)
        max_n = max(self.orders)
        self.mults = torch.tensor([[rng.randrange(1 << 20, 1 << 31) | 1 for _ in range(max_n)] for _ in range(n_tables)],
                                  dtype=torch.long)

    @property
    def n_tables(self) -> int:
        return len(self.orders) * self.heads

    @property
    def total_rows(self) -> int:
        return int(self.primes.sum())

    def to(self, device):
        for k in ("canon", "primes", "offsets", "mults"):
            setattr(self, k, getattr(self, k).to(device))
        return self

    def indices(self, input_ids: torch.Tensor) -> torch.Tensor:
        c = self.canon[input_ids]
        B, S = c.shape
        max_n = max(self.orders)
        padded = torch.cat([torch.zeros(B, max_n - 1, dtype=c.dtype, device=c.device), c], dim=1)
        shifted = [padded[:, max_n - 1 - k: max_n - 1 - k + S] for k in range(max_n)]
        out, t = [], 0
        for n in self.orders:
            for _ in range(self.heads):
                h = torch.zeros_like(c)
                for k in range(n):
                    h = h ^ (shifted[k] * self.mults[t, k])
                out.append(h % self.primes[t] + self.offsets[t])
                t += 1
        return torch.stack(out, dim=-1)

    def state(self) -> dict:
        return {"orders": self.orders, "heads": self.heads, "rows": self.rows, "seed": self.seed}


class TableHead(nn.Module):
    """The dense part of the table: projections, norms, closed gate, zero-initialised output projection (fp32)."""

    def __init__(self, hidden: int, n_tables: int, dim: int = 64, gate_bias: float = -4.0):
        super().__init__()
        self.hidden, self.n_tables, self.dim = hidden, n_tables, dim
        cat = n_tables * dim
        self.key = nn.Linear(cat, hidden, bias=False)
        self.value = nn.Linear(cat, hidden, bias=False)
        self.knorm = RMSNorm(hidden)
        self.qnorm = RMSNorm(hidden)
        self.out = nn.Linear(hidden, hidden, bias=False)
        nn.init.zeros_(self.out.weight)
        self.gate_bias = nn.Parameter(torch.tensor(float(gate_bias)))

    def forward(self, hidden: torch.Tensor, rows: torch.Tensor, return_gate: bool = False):
        """hidden (B, S, H); rows (B, S, n_tables, dim), any float dtype (rounded to bf16 here)."""
        e = rows.to(torch.bfloat16).float().flatten(-2)
        k = self.knorm(self.key(e))
        v = self.value(e)
        q = self.qnorm(hidden.float())
        gate = torch.sigmoid((q * k).sum(-1, keepdim=True) / math.sqrt(self.hidden) + self.gate_bias)
        out = self.out(gate * v)
        return (out, gate) if return_gate else out


# ---------------------------------------------------------------------------------------------------------------
# Row stores
# ---------------------------------------------------------------------------------------------------------------


def init_rows(n_rows: int, dim: int, seed: int, std: float = 0.02, chunk: int = 1 << 20,
              out: torch.Tensor | None = None) -> torch.Tensor:
    """N(0, std) rows in fp32, generated in chunks with a seeded generator (the same for every store); written
    into ``out`` if given (for example a memory-mapped tensor), so a large table never needs a second copy."""
    g = torch.Generator().manual_seed(seed)
    out = torch.empty(n_rows, dim, dtype=torch.float32) if out is None else out
    for a in range(0, n_rows, chunk):
        b = min(n_rows, a + chunk)
        out[a:b].normal_(0.0, std, generator=g)
    return out


class TrainRows:
    """fp32 master rows on the CPU with row-wise Adagrad. ``path`` set: memory-mapped from that .npy file."""

    def __init__(self, n_rows: int, dim: int, seed: int = 0, path: str | None = None, init: torch.Tensor | None = None):
        self.n_rows, self.dim = n_rows, dim
        if path is None:
            self.rows = init if init is not None else init_rows(n_rows, dim, seed)
        else:
            mm = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(n_rows, dim))
            self._mm = mm
            self.rows = torch.from_numpy(mm)
            if init is not None:
                self.rows.copy_(init)
            else:
                init_rows(n_rows, dim, seed, out=self.rows)
            mm.flush()
        self.acc = torch.zeros(n_rows, dtype=torch.float32)
        self.steps = 0

    def gather(self, uniq: torch.Tensor) -> torch.Tensor:
        return self.rows.index_select(0, uniq)

    @torch.no_grad()
    def adagrad(self, uniq: torch.Tensor, grad: torch.Tensor, lr: float, eps: float = 1e-8) -> None:
        g = grad.float()
        acc = self.acc.index_select(0, uniq) + g.pow(2).mean(1)
        self.acc.index_copy_(0, uniq, acc)
        upd = g * (lr / (acc.sqrt() + eps)).unsqueeze(1)
        self.rows.index_add_(0, uniq, -upd)
        self.steps += 1

    def save(self, path: str) -> None:
        np.save(path, self.rows.numpy())

    def bf16(self) -> torch.Tensor:
        return self.rows.to(torch.bfloat16)


class GPUStore:
    """All rows in bf16 on the GPU."""

    name = "vram"

    def __init__(self, rows_bf16: torch.Tensor, device="cuda"):
        self.rows = rows_bf16.to(device)

    def fetch(self, idx_cpu: torch.Tensor | None, idx_dev: torch.Tensor) -> torch.Tensor:
        return self.rows[idx_dev]


class RAMStore:
    """All rows in bf16 in pinned CPU memory; the rows a step needs are gathered on the CPU and copied over."""

    name = "ram"

    def __init__(self, rows_bf16: torch.Tensor, device="cuda"):
        self.rows = rows_bf16.cpu().pin_memory() if torch.cuda.is_available() else rows_bf16.cpu()
        self.device = device

    def fetch(self, idx_cpu: torch.Tensor, idx_dev: torch.Tensor | None = None) -> torch.Tensor:
        flat = idx_cpu.reshape(-1)
        r = self.rows.index_select(0, flat).view(*idx_cpu.shape, -1)
        return r.to(self.device, non_blocking=False)


def write_row_file(path: str, rows_bf16: torch.Tensor | None = None, n_rows: int | None = None, dim: int = 64,
                   seed: int = 0, chunk: int = 1 << 22) -> None:
    """Write rows as raw bf16 (2 bytes per value, row-major). Without rows: seeded random rows (speed tests)."""
    with open(path, "wb") as f:
        if rows_bf16 is not None:
            f.write(rows_bf16.contiguous().view(torch.int16).numpy().tobytes())
            return
        g = torch.Generator().manual_seed(seed)
        for a in range(0, n_rows, chunk):
            b = min(n_rows, a + chunk)
            f.write((torch.randn(b - a, dim, generator=g) * 0.02).to(torch.bfloat16).view(torch.int16).numpy().tobytes())


class FileStore:
    """Rows read from a raw bf16 file on the SSD, one ``os.pread`` per needed row (few rows: generation) or a
    memory-mapped gather (many rows: scoring). ``drop_cache()`` evicts the file from the page cache
    (posix_fadvise DONTNEED), so a measurement starts from the SSD rather than from RAM."""

    name = "ssd"

    def __init__(self, path: str, dim: int = 64, device="cuda", pread_max: int = 256):
        self.path, self.dim, self.device, self.pread_max = path, dim, device, pread_max
        self.row_bytes = 2 * dim
        self.fd = os.open(path, os.O_RDONLY)
        self.n_rows = os.fstat(self.fd).st_size // self.row_bytes
        self.mm = np.memmap(path, dtype=np.int16, mode="r", shape=(self.n_rows, dim))
        self.buf = torch.empty(pread_max, dim, dtype=torch.int16)
        if torch.cuda.is_available():
            self.buf = self.buf.pin_memory()

    def drop_cache(self) -> None:
        os.posix_fadvise(self.fd, 0, 0, os.POSIX_FADV_DONTNEED)

    def read_cpu(self, idx_cpu: torch.Tensor) -> torch.Tensor:
        flat = idx_cpu.reshape(-1)
        n = flat.numel()
        if n <= self.pread_max:
            b = self.buf[:n]
            bb = b.numpy()
            for i, r in enumerate(flat.tolist()):
                bb[i] = np.frombuffer(os.pread(self.fd, self.row_bytes, r * self.row_bytes), dtype=np.int16)
            return b
        return torch.from_numpy(np.ascontiguousarray(self.mm[flat.numpy()]))

    def fetch(self, idx_cpu: torch.Tensor, idx_dev: torch.Tensor | None = None) -> torch.Tensor:
        r = self.read_cpu(idx_cpu)
        return r.to(self.device).view(torch.bfloat16).view(*idx_cpu.shape, self.dim)

    def close(self):
        os.close(self.fd)


# ---------------------------------------------------------------------------------------------------------------
# Attaching the table to Loopie
# ---------------------------------------------------------------------------------------------------------------


class LoopieTable:
    """Hooks a table into a Loopie model (``model.model.layers[layer]`` or its ``mlp``).

    A pre-hook on ``model.model`` reads ``input_ids`` and keeps the running token context (reset at every forward
    that does not continue a filled ``loopie.LoopKV``), computes the row ids of the new positions and asks
    ``rows_fn(idx_cpu, idx_dev)`` for their rows. With ``prefetch=True`` that call runs in a thread while the
    layers below the injection point run, and the hook waits for it.
    ``rows_fn`` defaults to ``store.fetch``; training replaces it with a function returning a leaf tensor.
    """

    def __init__(self, model, hasher: Hasher, head: TableHead, layer: int = 2, site: str = "layer", store=None,
                 rows_fn=None, prefetch: bool = False):
        if site not in ("layer", "moe"):
            raise ValueError(site)
        self.model, self.hasher, self.head = model, hasher, head
        self.layer, self.site, self.store, self.prefetch = layer, site, store, prefetch
        self.rows_fn = rows_fn or (store.fetch if store is not None else None)
        self.enabled = True
        self.ctx: torch.Tensor | None = None
        self.rows: torch.Tensor | None = None
        self._thread: threading.Thread | None = None
        self._res: dict = {}
        self.calls = 0
        self.need_cpu_idx = store is None or not isinstance(store, GPUStore)
        self._h1 = model.model.register_forward_pre_hook(self._pre, with_kwargs=True)
        target = model.model.layers[layer] if site == "layer" else model.model.layers[layer].mlp
        self._h2 = target.register_forward_hook(self._post, with_kwargs=True)

    def _continuing(self) -> bool:
        from looptable import loopie

        cache = loopie._STATE["cache"]
        return cache is not None and cache.seq_len() > 0 and self.ctx is not None

    def _pre(self, module, args, kwargs):
        if not self.enabled:
            return None
        ids = kwargs.get("input_ids")
        if ids is None and args:
            ids = args[0]
        if ids is None:
            raise ValueError("LoopieTable needs input_ids")
        if self._continuing():
            keep = max(self.hasher.orders) - 1
            self.ctx = torch.cat([self.ctx[:, -keep:], ids], dim=1)
        else:
            self.ctx = ids
        idx_dev = self.hasher.indices(self.ctx)[:, -ids.shape[1]:]
        idx_cpu = idx_dev.cpu() if self.need_cpu_idx else None
        self.rows = None
        if self.prefetch:
            self._res = {}

            def work():
                self._res["rows"] = self.rows_fn(idx_cpu, idx_dev)

            self._thread = threading.Thread(target=work)
            self._thread.start()
        else:
            self.rows = self.rows_fn(idx_cpu, idx_dev)
        return None

    def _get_rows(self):
        if self.rows is None and self._thread is not None:
            self._thread.join()
            self._thread = None
            self.rows = self._res["rows"]
        return self.rows

    def _post(self, module, args, kwargs, output):
        if not self.enabled:
            return None
        hidden = output[0] if isinstance(output, tuple) else output
        if self.site == "moe":
            query = args[0] if args else kwargs["hidden_states"]
        else:
            query = hidden
        self.calls += 1
        delta = self.head(query, self._get_rows()).to(hidden.dtype)
        new = hidden + delta
        if isinstance(output, tuple):
            return (new, *output[1:])
        return new

    def remove(self):
        self._h1.remove()
        self._h2.remove()
