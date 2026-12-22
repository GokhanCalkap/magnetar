"""The table's n-gram hash: DeepSeek-V4.1's Engram hash, exactly as llama.cpp b12815 computes it.

Source of the scheme: llama.cpp b12815 `src/models/deepseek41.cpp` (`engram_hash`, the runtime) and
`conversion/deepseek41.py` (`engram_primes`, `engram_multipliers`: how the constants are made), both MIT, which follow
DeepSeek's `inference/engram.py`. Reusing it means llama.cpp's existing hash code can serve our table unchanged; only
the constants (stored in the GGUF) are ours.

Per position i with tokens t_0 = token i, t_1 = token i-1, ..., t_{N-1} (N = max n-gram size, 4 here):
  - each token goes through a token map; a position before the sequence start or a token outside the map is
    "blocked", and once a shift is blocked every longer shift is too; blocked tokens become the pad token's id;
  - rolling = t_0 * m_0; for o = 1 .. N-1: rolling ^= t_o * m_o; then for each head h of order o+1:
        row = rolling % prime[o-1][h] + offset[o-1][h]          (uint64 arithmetic)
So the heads of one order share the rolling value and differ only in their prime modulus.

Token map (ours): whitespace variants merged, case kept, no Unicode normalisation.

Optional name-path heads ("K-path"; our own, not in llama.cpp yet): the
key of a position is the identifier chain that ends there (tokens whose text, without leading whitespace, is made of
[A-Za-z0-9_.:]; a chain token that starts with whitespace is included and ends the chain), plus the current token as a
one-token tail when it is not a chain token itself (for example "("); at most KP_CAP tokens. The same definition as
scripts/table/s0_recurrence.py. rolling = XOR over o of (mapped token + 1) * kp_mult[o], o = 0 for the newest token;
row = rolling % kp_prime[h] + kp_offset[h]. Where no chain precedes the position, every K-path column reads the null
row (the last row of the table), which is kept at zero.
"""
from __future__ import annotations

import hashlib
import json
import math
import re

import numpy as np

DEAD = -1
KP_CAP = 12
CHAIN_RE = re.compile(r"^[A-Za-z0-9_.:]+$")


def is_prime(n: int) -> bool:
    if n < 2 or n % 2 == 0:
        return n == 2
    return all(n % d for d in range(3, math.isqrt(n) + 1, 2))


def make_primes(n_layers: int, max_ngram: int, n_heads: int, rows_per_head: int) -> list[list[list[int]]]:
    """As llama.cpp's engram_primes: [layer][order 2..max][head], the smallest unused primes >= rows_per_head."""
    seen: set[int] = set()
    out = []
    for _ in range(n_layers):
        per = []
        for _ in range(max_ngram - 1):
            sizes, cur = [], rows_per_head - 1
            for _ in range(n_heads):
                cand = cur + 1
                while not is_prime(cand) or cand in seen:
                    cand += 1
                cur = cand
                seen.add(cur)
                sizes.append(cur)
            per.append(sizes)
        out.append(per)
    return out


def make_multipliers(layer_ids: list[int], max_ngram: int, compressed_vocab: int) -> list[list[int]]:
    """As llama.cpp's engram_multipliers: odd, small enough that token * multiplier fits in int64."""
    bound = max(1, (np.iinfo(np.int64).max // compressed_vocab) // 2)
    rows = []
    for layer_id in layer_ids:
        rng = np.random.default_rng(10007 * layer_id)
        values = rng.integers(low=0, high=bound, size=(max_ngram,), dtype=np.int64)
        rows.append([int(v) * 2 + 1 for v in values])
    return rows


_WS = re.compile(r"[ \t\r\n]+")


def whitespace_key(text: str) -> str:
    """Merge whitespace variants only: runs of space/tab/CR/LF -> one space, then strip; whitespace-only -> ' '."""
    s = _WS.sub(" ", text)
    if s == " ":
        return " "
    s = s.strip()
    return s if s else text


def make_token_map(tokenizer) -> tuple[list[int], int]:
    """token id -> compressed id; tokens whose whitespace_key is equal share an id (case is kept)."""
    backend = tokenizer.backend_tokenizer
    key_to_new: dict[str, int] = {}
    lookup = [0] * len(tokenizer)
    for tid in range(len(tokenizer)):
        text = backend.decode([tid], skip_special_tokens=False)
        if "�" in text:                       # partial UTF-8 byte tokens: keep each distinct
            key = "\x00tok:" + backend.id_to_token(tid)
        else:
            key = whitespace_key(text)
        lookup[tid] = key_to_new.setdefault(key, len(key_to_new))
    return lookup, len(key_to_new)


def make_chain_classes(tokenizer) -> list[int]:
    """token id -> 0 (not a chain token), 1 (chain token), 2 (chain token whose text starts with whitespace)."""
    backend = tokenizer.backend_tokenizer
    out = []
    for tid in range(len(tokenizer)):
        text = backend.decode([tid], skip_special_tokens=False)
        s = text.lstrip()
        if s and "\ufffd" not in text and CHAIN_RE.match(s):
            out.append(2 if text[:1].isspace() else 1)
        else:
            out.append(0)
    return out


def next_primes(start: int, n: int, seen: set[int]) -> list[int]:
    out, cur = [], start - 1
    for _ in range(n):
        cand = cur + 1
        while not is_prime(cand) or cand in seen:
            cand += 1
        cur = cand
        seen.add(cur)
        out.append(cur)
    return out


class Hasher:
    """Row ids for token sequences. All constants are plain lists so they can be written to a GGUF unchanged."""

    def __init__(self, token_map: list[int], pad_token_id: int, layer_id: int = 5, max_ngram: int = 4,
                 n_heads: int = 4, rows_per_head: int = 2 ** 20, context: bool = True, kp_heads: int = 0,
                 chain_classes: list[int] | None = None, kp_rows_per_head: int | None = None):
        self.token_map = list(token_map)
        self.compressed_vocab = max(self.token_map) + 1
        self.pad_token_id = int(pad_token_id)
        self.layer_id, self.max_ngram, self.n_heads, self.rows_per_head = layer_id, max_ngram, n_heads, rows_per_head
        self.multipliers = make_multipliers([layer_id], max_ngram, self.compressed_vocab)[0]
        self.context = bool(context)
        if not self.context:
            # control table (S experiment): the earlier tokens get multiplier 0, so every column hashes the
            # current token only; same rows, heads and read path, and the same code path in llama.cpp
            self.multipliers = [self.multipliers[0]] + [0] * (max_ngram - 1)
        primes = make_primes(1, max_ngram, n_heads, rows_per_head)[0]
        self.primes = [p for per in primes for p in per]                       # column = (order - 2) * n_heads + h
        self.n_cols_ngram = len(self.primes)
        self.kp_heads = int(kp_heads)
        self.kp_rows_per_head = int(kp_rows_per_head or rows_per_head)
        self.kp_multipliers: list[int] = []
        self.chain_classes = None
        if self.kp_heads:
            if chain_classes is None or len(chain_classes) != len(self.token_map):
                raise ValueError("K-path heads need chain classes for every token")
            self.chain_classes = list(chain_classes)
            self.primes += next_primes(self.kp_rows_per_head, self.kp_heads, set(self.primes))
            bound = max(1, (np.iinfo(np.int64).max // (self.compressed_vocab + 1)) // 2)
            rng = np.random.default_rng(10007 * layer_id + 1)
            self.kp_multipliers = [int(v) * 2 + 1 for v in rng.integers(0, bound, size=(KP_CAP,), dtype=np.int64)]
        self.offsets = [sum(self.primes[:i]) for i in range(len(self.primes))]
        self.n_cols = len(self.primes)
        self.null_row = sum(self.primes) if self.kp_heads else None
        self.total_rows = sum(self.primes) + (1 if self.kp_heads else 0)
        self.n_prev = max(max_ngram - 1, KP_CAP - 1 if self.kp_heads else 0)
        self._map = np.asarray(self.token_map, dtype=np.int64)
        self._mult = np.asarray(self.multipliers, dtype=np.uint64)
        self._primes = np.asarray(self.primes, dtype=np.uint64)
        self._offs = np.asarray(self.offsets, dtype=np.uint64)
        self._pad = np.uint64(self._map[self.pad_token_id])
        if self.kp_heads:
            self._cls = np.asarray(self.chain_classes, dtype=np.int8)
            self._kpm = np.asarray(self.kp_multipliers, dtype=np.uint64)

    def cid(self, tokens: np.ndarray) -> np.ndarray:
        t = np.asarray(tokens, dtype=np.int64)
        ok = (t >= 0) & (t < len(self._map))
        return np.where(ok, self._map[np.clip(t, 0, len(self._map) - 1)], DEAD)

    def ids(self, tokens: np.ndarray, prev: np.ndarray | None = None) -> np.ndarray:
        """tokens: int [B, S], position 0 of each row is the first token of the window; prev: int [B, P], the tokens
        before the window, oldest first, DEAD (-1) where the sequence has not started (None: all sequence starts).
        P >= N-1 (the n-gram columns use the last N-1); with K-path heads P = self.n_prev gives exact K-path keys.
        Returns int64 [B, S, n_cols] absolute row ids."""
        tokens = np.atleast_2d(np.asarray(tokens, dtype=np.int64))
        B, S = tokens.shape
        n_prev = self.max_ngram - 1
        full_prev = prev
        if prev is None:
            prev = np.full((B, n_prev), DEAD, dtype=np.int64)
        prev = np.asarray(prev, dtype=np.int64)
        assert prev.shape[1] >= n_prev, "prev needs at least max_ngram - 1 tokens"
        prev = prev[:, prev.shape[1] - n_prev:]
        seq = np.concatenate([np.asarray(prev, dtype=np.int64), tokens], axis=1)   # [B, n_prev + S]
        c = np.where(seq == DEAD, DEAD, self.cid(seq))
        c[:, :n_prev] = np.where(np.asarray(prev) == DEAD, DEAD, c[:, :n_prev])
        out = np.empty((B, S, self.n_cols), dtype=np.int64)
        blocked = np.zeros((B, S), dtype=bool)
        rolling = None
        for s in range(self.max_ngram):
            cs = c[:, n_prev - s: n_prev - s + S]                                    # token at shift s
            blocked = blocked | (cs == DEAD)
            t = np.where(blocked, self._pad, cs.astype(np.uint64)).astype(np.uint64)
            term = t * self._mult[s]
            if s == 0:
                rolling = term
                continue
            rolling = rolling ^ term
            for h in range(self.n_heads):
                col = (s - 1) * self.n_heads + h
                out[:, :, col] = (rolling % self._primes[col] + self._offs[col]).astype(np.int64)
        if self.kp_heads:
            if full_prev is None:
                full_prev = np.full((B, 0), DEAD, dtype=np.int64)
            out[:, :, self.n_cols_ngram:] = self.kp_ids(np.concatenate([np.asarray(full_prev, np.int64), tokens], 1),
                                                         np.asarray(full_prev).shape[1])
        return out

    def kp_rolling(self, seq: np.ndarray, start: int):
        """seq int [L] (DEAD where not started) -> (defined bool [L - start], rolling uint64 [L - start]) for the
        positions >= start."""
        c = np.where(seq == DEAD, DEAD, self.cid(seq)).tolist()
        cls = np.where(seq == DEAD, -1, self._cls[np.clip(seq, 0, len(self._cls) - 1)]).tolist()
        mult = self.kp_multipliers
        n = len(seq) - start
        ok = [False] * n
        res = [0] * n
        for p in range(start, len(seq)):
            j, elems, n_chain = p, [], 0
            if cls[j] < 0:
                continue
            if cls[j] == 0:                                  # one-token tail, e.g. "("
                elems.append(c[j]); j -= 1
            while j >= 0 and len(elems) < KP_CAP and cls[j] > 0:
                elems.append(c[j]); n_chain += 1
                if cls[j] == 2:                              # a chain token after whitespace starts the chain
                    break
                j -= 1
            if not n_chain:
                continue
            r = 0
            for o, e in enumerate(elems):
                r ^= ((e + 1) * mult[o]) & 0xFFFFFFFFFFFFFFFF   # uint64 arithmetic
            res[p - start] = r
            ok[p - start] = True
        return np.asarray(ok, dtype=bool), np.asarray(res, dtype=np.uint64)

    def kp_ids(self, seq: np.ndarray, start: int) -> np.ndarray:
        """int [B, L] -> int64 [B, L - start, kp_heads] K-path row ids (the null row where no chain precedes)."""
        B, L = seq.shape
        out = np.empty((B, L - start, self.kp_heads), dtype=np.int64)
        for b in range(B):
            flag, r = self.kp_rolling(seq[b], start)
            for h in range(self.kp_heads):
                col = self.n_cols_ngram + h
                ids = (r % self._primes[col] + self._offs[col]).astype(np.int64)
                out[b, :, h] = np.where(flag, ids, self.null_row)
        return out

    def state(self) -> dict:
        return {"layer_id": self.layer_id, "max_ngram": self.max_ngram, "n_heads": self.n_heads,
                "rows_per_head": self.rows_per_head, "pad_token_id": self.pad_token_id, "context": self.context,
                "multipliers": self.multipliers, "primes": self.primes, "offsets": self.offsets,
                "token_map_sha256": hashlib.sha256(np.asarray(self.token_map, dtype=np.int64).tobytes()).hexdigest(),
                "compressed_vocab": self.compressed_vocab,
                **({"kp_heads": self.kp_heads, "kp_rows_per_head": self.kp_rows_per_head,
                    "kp_multipliers": self.kp_multipliers, "kp_cap": KP_CAP,
                    "chain_classes_sha256": hashlib.sha256(np.asarray(self.chain_classes, dtype=np.int8).tobytes())
                    .hexdigest()} if self.kp_heads else {})}

    def save(self, path: str) -> None:
        extra = {"chain_classes": self.chain_classes} if self.kp_heads else {}
        json.dump({**self.state(), "token_map": self.token_map, **extra}, open(path, "w"))

    @classmethod
    def load(cls, path: str) -> "Hasher":
        d = json.load(open(path))
        h = cls(d["token_map"], d["pad_token_id"], d["layer_id"], d["max_ngram"], d["n_heads"], d["rows_per_head"],
                d.get("context", True), d.get("kp_heads", 0), d.get("chain_classes"), d.get("kp_rows_per_head"))
        d.setdefault("context", True)
        assert h.state() == {k: d[k] for k in h.state()}, "hasher constants differ from the saved ones"
        return h
