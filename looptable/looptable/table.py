"""A trainable hashed n-gram table attached to a frozen looped model.

Design after Engram (DeepSeek, arXiv 2601.07372; official demo code https://github.com/deepseek-ai/Engram,
Apache-2.0, read but not copied), smaller and simplified:
- token ids are collapsed to canonical ids (decode, NFKC, lowercase, strip surrounding whitespace, re-index);
  id 0 is reserved for "before the start of the text" and for the padding/end-of-text token;
- for every position, the suffix 2-gram and 3-gram of canonical ids is hashed by several heads per order
  (multiplicative-XOR hash, one prime-sized table per head);
- the retrieved rows are concatenated and projected to a key and a value of the model's hidden size; the key is
  RMS-normalised, a sigmoid gate compares it with the RMS-normalised hidden state (the query), and the gated value
  goes through an output projection that starts at zero, so the untrained table leaves the model unchanged;
- the result is added to the residual stream after one decoder layer. Ouro runs the same layers every loop, so a
  hook on that layer injects on every loop (default) or, as a variant, on the first loop only.
Simplification against Engram: no depthwise causal convolution after the gate (keeps incremental generation
simple).
"""

from __future__ import annotations

import math
import random
import unicodedata

import torch
from torch import nn


def canonical_map(tok) -> torch.Tensor:
    """LongTensor over the vocabulary: token id -> canonical id (0 for end-of-text/padding)."""
    vocab = tok.get_vocab()
    n = max(vocab.values()) + 1
    out = torch.zeros(n, dtype=torch.long)
    seen: dict[str, int] = {}
    special = set(tok.all_special_ids)
    for t, i in sorted(vocab.items(), key=lambda x: x[1]):
        if i in special:
            out[i] = 0
            continue
        s = unicodedata.normalize("NFKC", tok.convert_tokens_to_string([t])).lower().strip()
        if s not in seen:
            seen[s] = len(seen) + 1
        out[i] = seen[s]
    return out


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    r = int(math.isqrt(n))
    return all(n % f for f in range(3, r + 1, 2))


def distinct_primes_below(n: int, k: int) -> list[int]:
    out, x = [], n - 1
    while len(out) < k:
        if _is_prime(x):
            out.append(x)
        x -= 1
    return out


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


class NgramTable(nn.Module):
    def __init__(self, canon: torch.Tensor, hidden: int, orders=(2, 3), heads: int = 4, rows: int = 2**18,
                 dim: int = 64, seed: int = 0, init_std: float = 0.02):
        super().__init__()
        self.orders = tuple(orders)
        self.heads = heads
        self.dim = dim
        self.hidden = hidden
        self.register_buffer("canon", canon.clone().long(), persistent=True)
        n_tables = len(self.orders) * heads
        primes = distinct_primes_below(rows, n_tables)
        self.register_buffer("primes", torch.tensor(primes, dtype=torch.long), persistent=True)
        offsets = [0]
        for p in primes[:-1]:
            offsets.append(offsets[-1] + p)
        self.register_buffer("offsets", torch.tensor(offsets, dtype=torch.long), persistent=True)
        rng = random.Random(seed)
        max_n = max(self.orders)
        mults = [[rng.randrange(1 << 20, 1 << 31) | 1 for _ in range(max_n)] for _ in range(n_tables)]
        self.register_buffer("mults", torch.tensor(mults, dtype=torch.long), persistent=True)
        self.emb = nn.Embedding(sum(primes), dim)
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            self.emb.weight.normal_(0.0, init_std, generator=g)
        cat = n_tables * dim
        self.key = nn.Linear(cat, hidden, bias=False)
        self.value = nn.Linear(cat, hidden, bias=False)
        self.knorm = RMSNorm(hidden)
        self.qnorm = RMSNorm(hidden)
        self.out = nn.Linear(hidden, hidden, bias=False)
        nn.init.zeros_(self.out.weight)

    @property
    def n_tables(self):
        return len(self.orders) * self.heads

    def indices(self, input_ids: torch.Tensor) -> torch.Tensor:
        """(B, S) token ids -> (B, S, n_tables) global row ids into self.emb."""
        c = self.canon[input_ids]  # (B, S)
        B, S = c.shape
        max_n = max(self.orders)
        padded = torch.cat([torch.zeros(B, max_n - 1, dtype=c.dtype, device=c.device), c], dim=1)
        # shifted[k] = token k positions back (k = 0 is the current token)
        shifted = [padded[:, max_n - 1 - k: max_n - 1 - k + S] for k in range(max_n)]
        out = []
        t = 0
        for n in self.orders:
            for _ in range(self.heads):
                h = torch.zeros_like(c)
                for k in range(n):
                    h = h ^ (shifted[k] * self.mults[t, k])
                out.append(h % self.primes[t] + self.offsets[t])
                t += 1
        return torch.stack(out, dim=-1)

    def forward(self, hidden: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        h = hidden.float()
        e = self.emb(idx).flatten(-2)  # (B, S, n_tables * dim)
        k = self.knorm(self.key(e))
        v = self.value(e)
        q = self.qnorm(h)
        gate = torch.sigmoid((q * k).sum(-1, keepdim=True) / math.sqrt(self.hidden))
        return self.out(gate * v)


class SeenNgrams:
    """Exact set of canonical n-grams seen in a training text (follow-up check F1).

    N-grams are the same suffix n-grams the table hashes (canonical ids, id 0 before the start of a sequence), packed
    into one int64 each (16 bits per canonical id), kept sorted and looked up with searchsorted. `active(input_ids)`
    is True at a position if its n-gram of any order in `orders` was seen.
    """

    BITS = 16

    def __init__(self, canon: torch.Tensor, keys: dict[int, torch.Tensor], orders):
        self.canon = canon
        self.keys = keys
        self.orders = tuple(orders)

    @classmethod
    def from_sequences(cls, canon: torch.Tensor, seqs, orders=(2, 3)):
        if int(canon.max()) >= 1 << cls.BITS:
            raise ValueError("canonical ids do not fit in 16 bits")
        keys = {}
        for n in orders:
            parts = [cls._pack(canon[torch.tensor([s], dtype=torch.long)], n).flatten() for s in seqs if len(s)]
            keys[n] = torch.unique(torch.cat(parts)) if parts else torch.zeros(0, dtype=torch.long)
        return cls(canon, keys, orders)

    @classmethod
    def _pack(cls, c: torch.Tensor, n: int) -> torch.Tensor:
        """(B, S) canonical ids -> (B, S) packed suffix n-gram keys."""
        B, S = c.shape
        padded = torch.cat([torch.zeros(B, n - 1, dtype=c.dtype, device=c.device), c], dim=1)
        key = torch.zeros_like(c)
        for k in range(n):  # k positions back
            key = key | (padded[:, n - 1 - k: n - 1 - k + S] << (cls.BITS * k))
        return key

    def to(self, device):
        self.canon = self.canon.to(device)
        self.keys = {n: k.to(device) for n, k in self.keys.items()}
        return self

    def with_orders(self, orders):
        return SeenNgrams(self.canon, {n: self.keys[n] for n in orders}, orders)

    def active(self, input_ids: torch.Tensor) -> torch.Tensor:
        c = self.canon[input_ids]
        out = torch.zeros(c.shape, dtype=torch.bool, device=c.device)
        for n in self.orders:
            keys = self.keys[n]
            if keys.numel() == 0:
                continue
            q = self._pack(c, n)
            pos = torch.searchsorted(keys, q).clamp(max=keys.numel() - 1)
            out |= keys[pos] == q
        return out


class TableAttachment:
    """Hooks an NgramTable into an Ouro-style model (model.model.layers[layer]).

    A pre-hook on model.model reads input_ids and keeps the running token context of the current sequence (reset
    on every forward without a filled cache), so n-gram ids are right during cached generation too.
    """

    def __init__(self, model, table: NgramTable, layer: int = 2, first_loop_only: bool = False):
        self.model = model
        self.table = table
        self.layer = layer
        self.first_loop_only = first_loop_only
        self.enabled = True
        self.ctx: torch.Tensor | None = None
        self.idx: torch.Tensor | None = None
        self.mask: SeenNgrams | None = None  # F1: if set, the table's output is zero where the n-gram was not seen
        self.act: torch.Tensor | None = None
        self.calls = 0
        self._h1 = model.model.register_forward_pre_hook(self._pre, with_kwargs=True)
        self._h2 = model.model.layers[layer].register_forward_hook(self._post, with_kwargs=True)

    def _pre(self, module, args, kwargs):
        ids = kwargs.get("input_ids")
        if ids is None and args:
            ids = args[0]
        if ids is None:
            raise ValueError("TableAttachment needs input_ids")
        past = kwargs.get("past_key_values")
        if past is not None and past.get_seq_length() > 0 and self.ctx is not None:
            self.ctx = torch.cat([self.ctx, ids], dim=1)
        else:
            self.ctx = ids
        self.idx = self.table.indices(self.ctx)[:, -ids.shape[1]:]
        self.act = None if self.mask is None else self.mask.active(self.ctx)[:, -ids.shape[1]:]
        return None

    def _post(self, module, args, kwargs, output):
        if not self.enabled:
            return None
        if self.first_loop_only and int(kwargs.get("current_ut", 0)) > 0:
            return None
        hidden = output[0] if isinstance(output, tuple) else output
        self.calls += 1
        delta = self.table(hidden, self.idx)
        if self.act is not None:
            delta = delta * self.act.unsqueeze(-1).to(delta.dtype)
        delta = delta.to(hidden.dtype)
        new = hidden + delta
        if isinstance(output, tuple):
            return (new, *output[1:])
        return new

    def remove(self):
        self._h1.remove()
        self._h2.remove()
