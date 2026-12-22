"""Retriever v0 for knowledge injection before the loop (prereg/inject_retriever_v0.md).

No model, CPU only, milliseconds per query. The store holds two kinds of text:
  * "docs":  the upstream docs sections of the installed versions (data/kgap/s/docs/<area>.jsonl, 608 sections in 12
             areas, built by scripts/kgap/sdocs_<area>.py), cut into chunks of at most CHUNK_CHARS characters at
             headings and blank lines; every chunk keeps its section title as its first line;
  * "notes": the 196 short docs packs of the screen items (data/kgap/screen/*.jsonl, field "docs"), each one note.
             For a screen item its **own** note is never retrievable (leave-own-out): the store then holds only notes
             written for other tasks, as a card store written without seeing the task would.
The 164 held-out items (G0 held-out split, data/kgap/s/heldout) are not read by this file.

Query: the task prompt only. Steps: (1) find the libraries the prompt names (LIB_PATTERNS, matched on the prompt);
(2) candidates = chunks whose library tag is among them (all chunks if none is found); (3) rank by BM25 over code-aware
tokens; (4) take chunks in rank order while the total stays within BUDGET_CHARS and MAX_CHUNKS.

usage (repository root):
  retriever.py stats                         store size per library tag
  retriever.py proxy [--budget N] [--k K]    offline proxy on the screen set -> stdout (no model)
  retriever.py build --out FILE [--budget N] [--k K]
                                             retrieved context per screen item (leave-own-out) -> FILE (jsonl)
  retriever.py query "prompt text"           print the context for one prompt (all notes allowed)
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import re
import sys
from collections import Counter, defaultdict

CHUNK_CHARS = 1500
BUDGET_CHARS = 4500
MAX_CHUNKS = 4
K1, B = 1.2, 0.75
SCREEN_GLOB = "data/kgap/screen/*.jsonl"
DOCS_GLOB = "data/kgap/s/docs/*.jsonl"

# S docs area -> library tags of the store (the screen calls Blender's tasks "blender-gn" and YARA-X "yara")
AREA_TAGS = {"blender": ["blender-gn"], "yara-x": ["yara"]}

# library tag -> patterns that name it in a prompt (case-insensitive unless the pattern sets (?-i))
LIB_PATTERNS = {
    "threejs": [r"three\.js", r"`three`"], "gltf": [r"gltf-transform"], "trimesh": [r"\btrimesh\b"],
    "open3d": [r"\bopen3d\b"], "blender-gn": [r"\bblender\b", r"\bbpy\b"], "numpy": [r"\bnumpy\b"],
    "polars": [r"\bpolars\b"], "torch": [r"\bpytorch\b", r"\btorch\b"], "transformers": [r"\btransformers\b"],
    "sklearn": [r"scikit-learn", r"\bsklearn\b"], "postgres": [r"\bpostgresql\b", r"\bpostgres\b"],
    "sqlite": [r"\bsqlite\b"], "redis": [r"\bredis\b"], "mongodb": [r"\bmongodb\b", r"\bpymongo\b"],
    "sqlalchemy": [r"\bsqlalchemy\b"], "drizzle": [r"\bdrizzle\b"], "node": [r"\bnode\.js\b", r"\bnode:\w"],
    "typescript": [r"\btypescript\b"], "rust": [r"(?-i:\bRust\b)"], "go": [r"(?-i:\bGo \d)", r"\bgolang\b"],
    "cpp": [r"c\+\+"], "bash": [r"(?-i:\bBash\b)"], "powershell": [r"\bpowershell\b"],
    "crypto": [r"\bcryptography\b", r"\bopenssl\b", r"`ssl`"], "yara": [r"\byara"], "sigma": [r"\bpysigma\b",
    r"(?-i:\bSigma\b)"], "suricata": [r"\bsuricata\b"], "scapy": [r"\bscapy\b"],
    "pe": [r"\bpefile\b", r"\blief\b", r"\bcapstone\b", r"(?-i:\bPE\b)"], "logs": [r"\bsysmon\b", r"\baudit\b"],
    # (the patterns of four tools whose five tasks are not released were removed from this copy)
    "fastapi": [r"\bfastapi\b"], "pydantic": [r"\bpydantic\b"], "httpx": [r"\bhttpx2?\b"],
    "playwright": [r"\bplaywright\b"], "mcp-py": [r"mcp python sdk", r"package `mcp`"],
    "mcp-ts": [r"mcp typescript sdk", r"@modelcontextprotocol"], "react": [r"(?-i:\bReact\b)"],
    "git": [r"(?-i:\bgit \d)", r"\bgit\b"], "gha": [r"github actions"], "django": [r"\bdjango\b"],
    "python": [r"(?-i:\bPython 3\.1[3-5])"],
}
WEAK_TAGS = {"python"}   # named in most Python prompts only as the runtime: used only if nothing else is found

STOP = set("""a an and are as at be by for from has have if in into is it its of on or that the then this to was
were will with which when where while not no can may must should use used using write returns return value values
function functions one two each every given only than other also so such these those their they them it's
""".split())


# ---------------------------------------------------------------- tokens
def tokens(text: str) -> list[str]:
    """Code-aware tokens: identifiers and dotted names, lower-cased; a dotted or snake/camel name also yields its
    parts, so `pl.DataFrame.join` matches `join` and `DataFrame`."""
    out = []
    for m in re.finditer(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*", text):
        w = m.group(0)
        parts = w.split(".")
        cand = [w] if len(parts) > 1 else []
        for p in parts:
            cand.append(p)
            sub = [s for s in re.split(r"_|(?<=[a-z0-9])(?=[A-Z])", p) if s]
            if len(sub) > 1:
                cand += sub
        for c in cand:
            c = c.lower()
            if len(c) > 1 and c not in STOP:
                out.append(c)
    return out


# ---------------------------------------------------------------- store
def chunk_section(title: str, text: str) -> list[str]:
    """Cut one docs section at headings, then at blank lines, into pieces of at most CHUNK_CHARS (a single paragraph
    longer than that is cut hard); each piece starts with the section title."""
    blocks = re.split(r"\n(?=#{1,6} )", text)
    room = CHUNK_CHARS - len(title) - 1
    paras = []
    for b in blocks:
        for p in re.split(r"\n\s*\n", b):
            if not p.strip():
                continue
            if len(p) <= room:
                paras.append(p)
                continue
            cur = ""   # a long paragraph (e.g. an API listing) is cut at line ends first
            for ln in p.split("\n"):
                if cur and len(cur) + len(ln) + 1 > room:
                    paras.append(cur); cur = ""
                cur = (cur + "\n" + ln) if cur else ln
            if cur:
                paras.append(cur)
    pieces, cur = [], ""
    for p in paras:
        while len(p) > room:
            if cur:
                pieces.append(cur); cur = ""
            pieces.append(p[:room]); p = p[room:]
        if len(cur) + len(p) + 2 > room and cur:
            pieces.append(cur); cur = ""
        cur = (cur + "\n\n" + p) if cur else p
    if cur:
        pieces.append(cur)
    return [f"{title}\n{x.strip()}" for x in pieces if x.strip()]


def load_screen():
    items = {}
    for path in sorted(glob.glob(SCREEN_GLOB)):
        for line in open(path, encoding="utf-8"):
            t = json.loads(line)
            items[t["id"]] = t
    return items


def build_store():
    """-> list of dicts {cid, kind, tag, source, text}"""
    store = []
    for path in sorted(glob.glob(DOCS_GLOB)):
        for line in open(path, encoding="utf-8"):
            s = json.loads(line)
            tags = AREA_TAGS.get(s["area"], [s["area"]])
            for n, piece in enumerate(chunk_section(s["title"], s["text"])):
                for tag in tags:
                    store.append({"cid": f"docs:{s['id']}#{n}", "kind": "docs", "tag": tag, "source": s["id"],
                                  "text": piece})
    for i, t in sorted(load_screen().items()):
        store.append({"cid": f"note:{i}", "kind": "note", "tag": t["lib"], "source": i, "text": t["docs"].strip()})
    return store


class Index:
    def __init__(self, store):
        self.store = store
        self.toks = [Counter(tokens(c["text"])) for c in store]
        self.len = [sum(c.values()) for c in self.toks]
        self.avg = sum(self.len) / len(self.len)
        df = Counter()
        for c in self.toks:
            df.update(c.keys())
        n = len(store)
        self.idf = {w: math.log(1 + (n - d + 0.5) / (d + 0.5)) for w, d in df.items()}
        self.by_tag = defaultdict(list)
        for j, c in enumerate(store):
            self.by_tag[c["tag"]].append(j)

    def bm25(self, q: Counter, j: int) -> float:
        tf, L, s = self.toks[j], self.len[j], 0.0
        for w, qn in q.items():
            f = tf.get(w)
            if f:
                s += self.idf[w] * f * (K1 + 1) / (f + K1 * (1 - B + B * L / self.avg))
        return s

    def retrieve(self, prompt: str, exclude=(), budget=BUDGET_CHARS, k=MAX_CHUNKS):
        libs = detect_libs(prompt)
        strong = [t for t in libs if t not in WEAK_TAGS]
        use = strong or libs
        cand = [j for t in use for j in self.by_tag.get(t, [])] if use else list(range(len(self.store)))
        cand = [j for j in cand if self.store[j]["cid"] not in exclude]
        q = Counter(tokens(prompt))
        ranked = sorted(((self.bm25(q, j), j) for j in cand), key=lambda x: (-x[0], x[1]))
        picked, total = [], 0
        for s, j in ranked:
            if s <= 0 or len(picked) >= k:
                break
            n = len(self.store[j]["text"]) + 2
            if total + n > budget:
                continue
            picked.append((s, j)); total += n
        return {"libs": libs, "used_tags": use,
                "chunks": [{"cid": self.store[j]["cid"], "kind": self.store[j]["kind"], "score": round(s, 3)}
                           for s, j in picked],
                "context": "\n\n".join(self.store[j]["text"] for _, j in picked)}


def detect_libs(prompt: str) -> list[str]:
    found = []
    for tag, pats in LIB_PATTERNS.items():
        if any(re.search(p, prompt, re.I) for p in pats):
            found.append(tag)
    return found


# ---------------------------------------------------------------- screen use
def screen_contexts(budget=BUDGET_CHARS, k=MAX_CHUNKS):
    items = load_screen()
    idx = Index(build_store())
    out = {}
    for i, t in sorted(items.items()):
        r = idx.retrieve(t["prompt"], exclude={f"note:{i}"}, budget=budget, k=k)
        out[i] = dict(r, id=i, lib=t["lib"])
    return items, idx, out


def api_names(t):
    """Names the item's own metadata says the task turns on (for the offline proxy only; never seen by the
    retriever): the last part of each dotted API name, at least 4 characters, else the full name."""
    names = set()
    for a in t.get("apis") or []:
        last = re.split(r"[.:/ ]+", a.strip("`() "))[-1]
        names.add((last if len(last) >= 4 else a).lower())
    return {n for n in names if n}


def cmd_proxy(a):
    items, idx, ctx = screen_contexts(a.budget, a.k)
    rows, own_rank = [], []
    for i, t in items.items():
        names = api_names(t)
        text = ctx[i]["context"].lower()
        hit = sum(n in text for n in names) / len(names) if names else None
        rows.append((t["domain"], t["lib"], hit, len(ctx[i]["context"]), bool(ctx[i]["chunks"]),
                     t["lib"] in ctx[i]["libs"]))
        # own note in the pool: where would it rank? (descriptive: ranking quality with a perfect store)
        r = idx.retrieve(t["prompt"], exclude=(), budget=10 ** 9, k=10 ** 9)
        cids = [c["cid"] for c in r["chunks"]]
        own_rank.append(cids.index(f"note:{i}") + 1 if f"note:{i}" in cids else None)
    hits = [r[2] for r in rows if r[2] is not None]
    print(f"budget {a.budget} k {a.k}: items {len(rows)}, lib detected {sum(r[5] for r in rows)}, "
          f"non-empty {sum(r[4] for r in rows)}, mean chars {sum(r[3] for r in rows) / len(rows):.0f}")
    print(f"API-name recall (proxy): mean {sum(hits) / len(hits):.3f}, all names {sum(h == 1 for h in hits)}, "
          f"none {sum(h == 0 for h in hits)} of {len(hits)}")
    ok = [r for r in own_rank if r]
    print(f"own note in pool: rank 1 {sum(r == 1 for r in ok)}, top 3 {sum(r <= 3 for r in ok)}, "
          f"not retrievable {sum(r is None for r in own_rank)} of {len(own_rank)}")
    dom = defaultdict(list)
    for d, lib, h, *_ in rows:
        if h is not None:
            dom[d].append(h)
    print("by domain:", {d: round(sum(v) / len(v), 2) for d, v in sorted(dom.items())})
    if a.missed:
        print("lib not detected:", [i for (d, lib, h, n, ne, det), i in zip(rows, items) if not det])


def cmd_build(a):
    items, _, ctx = screen_contexts(a.budget, a.k)
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        for i in sorted(ctx):
            f.write(json.dumps(ctx[i], ensure_ascii=False) + "\n")
    print(f"wrote {len(ctx)} contexts to {a.out}")


def cmd_stats(a):
    st = build_store()
    c = Counter((x["tag"], x["kind"]) for x in st)
    for k, v in sorted(c.items()):
        print(k, v)
    print("chunks", len(st))


def cmd_query(a):
    idx = Index(build_store())
    r = idx.retrieve(a.prompt)
    print(json.dumps({k: v for k, v in r.items() if k != "context"}, indent=1))
    print(r["context"])


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("stats")
    g = sub.add_parser("proxy"); g.add_argument("--budget", type=int, default=BUDGET_CHARS)
    g.add_argument("--k", type=int, default=MAX_CHUNKS); g.add_argument("--missed", action="store_true")
    g = sub.add_parser("build"); g.add_argument("--out", required=True)
    g.add_argument("--budget", type=int, default=BUDGET_CHARS); g.add_argument("--k", type=int, default=MAX_CHUNKS)
    g = sub.add_parser("query"); g.add_argument("prompt")
    a = p.parse_args()
    {"stats": cmd_stats, "proxy": cmd_proxy, "build": cmd_build, "query": cmd_query}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
