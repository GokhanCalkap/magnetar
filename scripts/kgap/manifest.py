"""Fix the knowledge-gap set before any model run: dev / held-out split and content hashes.

Split: within each library, items are ordered by sha256("kgap-split-2026-11-29:" + id) and the first half (rounded
up) is "dev" (used for G0 and any tuning), the rest "heldout" (only for the final comparison). The split depends on
the ids alone, so adding items later does not move existing ones.
Each item's hash covers prompt, setup, check, ref and docs, so any later edit of an item is visible.

usage:  manifest.py write OUT.json data/kgap/*.jsonl      (the item files themselves stay out of git)
        manifest.py write-screen OUT.json data/kgap/screen/*.jsonl
                                                           every item gets split "screen" (domain screen:
                                                           tuning items, never used in a final comparison)
        manifest.py verify MANIFEST.json                   re-hashes the files and items and reports differences
"""
import hashlib
import json
import sys

SALT = "kgap-split-2026-11-29:"


def item_hash(t):
    s = json.dumps({k: t[k] for k in ("prompt", "setup", "check", "ref", "docs")}, sort_keys=True)
    return hashlib.sha256(s.encode()).hexdigest()


def split(ids):
    order = sorted(ids, key=lambda i: hashlib.sha256((SALT + i).encode()).hexdigest())
    n_dev = (len(order) + 1) // 2
    return {i: ("dev" if k < n_dev else "heldout") for k, i in enumerate(order)}


def build(paths, screen=False):
    out = {"salt": SALT, "files": {}, "items": {}, "screen": screen}
    for p in paths:
        raw = open(p, "rb").read()
        tasks = [json.loads(l) for l in raw.decode("utf-8").splitlines() if l.strip()]
        sp = {t["id"]: "screen" for t in tasks} if screen else split([t["id"] for t in tasks])
        out["files"][p.replace("\\", "/")] = {"sha256": hashlib.sha256(raw).hexdigest(), "n": len(tasks),
                                              "n_dev": sum(v == "dev" for v in sp.values())}
        for t in tasks:
            out["items"][t["id"]] = {"split": sp[t["id"]], "lib": t["lib"], "sha256": item_hash(t),
                                     "change": t["change"], **({"domain": t["domain"]} if "domain" in t else {})}
    return out


if __name__ == "__main__":
    if sys.argv[1] in ("write", "write-screen"):
        m = build(sys.argv[3:], screen=sys.argv[1] == "write-screen")
        json.dump(m, open(sys.argv[2], "w"), indent=1)
        for f, v in m["files"].items():
            print(f, v["n"], "items,", v["n_dev"], "dev")
    elif sys.argv[1] == "verify":
        m = json.load(open(sys.argv[2]))
        now = build(list(m["files"]), screen=m.get("screen", False))
        bad = [i for i in m["items"] if now["items"].get(i, {}).get("sha256") != m["items"][i]["sha256"]]
        new = [i for i in now["items"] if i not in m["items"]]
        print(json.dumps({"changed_or_missing": bad, "new": new}, indent=1))
        sys.exit(1 if bad else 0)
    else:
        sys.exit(__doc__)
