"""Inputs for tools/logitcap/teachercap (phase 2, part 3b / part 4): the S training texts with their teacher prefix.

The teacher is our phase-1 model with the task's docs in context: the prefix is what
the model saw when it answered with docs in the screen runs, rendered with the model's own chat template (system
message "Thinking effort level: 0.9", the default and the serving profile's effort; then the user message
g0.WRAP(docs, prompt)). The continuation is the training text (assistant thinking + answer, already in the template's
format, see scripts/kgap/restyle.py assemble) followed by <|content_model_end_sampling|>, the token the template puts
after every assistant message, so the student also learns where to stop. No BOS (the GGUF has add_bos_token false).

usage (from the repository root, .venv-table python):
  prep.py build [--out data/teacher/s] [--limit-groups N] [--name input]   all S texts -> OUT/NAME.txt + NAME.json
  prep.py checktok [--n 6]       tokenizer.json vs llama.cpp's llama-tokenize on the real GGUF, rendered strings
  prep.py checktpl               the hand-written prefix vs the GGUF's chat template rendered with jinja2
  prep.py student [--out data/teacher/s]  the student's inputs (no docs in the prefix) -> OUT/student.txt
  prep.py ebuild [--out data/teacher/e]   inputs of check E (prereg/phase2_teacher.md), see cmd_ebuild
"""
import argparse
import glob
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts", "kgap"))
import g0  # noqa: E402  (WRAP: the docs wrapper used in G0, the screen, the API pilot and the S answers)

HF_DIR = os.environ.get("BASE_HF_DIR", os.path.join("models", "base-hf"))
TOKENIZER = os.path.join(HF_DIR, "tokenizer.json")
TEMPLATE = os.path.join(HF_DIR, "chat_template.jinja")  # equal to the GGUF's (checked)
REAL = os.environ.get("BASE_GGUF", os.path.join("models", "base-model.gguf"))
TOKENIZE_EXE = os.environ.get("LLAMA_TOKENIZE", "llama-tokenize")
TRAIN = os.path.join(ROOT, "data", "kgap", "s", "train")
EFFORT = 0.9
END = "<|content_model_end_sampling|>"


def prefix_text(user):
    return (f"<|message_system|><|content_text|>Thinking effort level: {EFFORT}<|end_message|>"
            f"<|message_user|><|content_text|>{user}<|end_message|>")


def student_prefix_text(prompt):
    """What the student sees: the same chat without the docs."""
    return prefix_text(prompt)


def teacher_user(r):
    return g0.WRAP.format(docs=r["docs"], prompt=r["prompt"])


def load_rows():
    rows = []
    for f in sorted(glob.glob(os.path.join(TRAIN, "*.jsonl"))):
        with open(f, encoding="utf-8") as fh:
            rows += [json.loads(line) for line in fh]
    return rows


def tokenizer():
    from tokenizers import Tokenizer
    return Tokenizer.from_file(TOKENIZER)


def enc(tok, s):
    return tok.encode(s, add_special_tokens=False).ids


def cmd_build(a):
    tok = tokenizer()
    rows = load_rows()
    groups = {}
    for r in rows:
        groups.setdefault(r["task_id"], []).append(r)
    gids = list(groups)
    if a.limit_groups:
        gids = gids[: a.limit_groups]
    os.makedirs(a.out, exist_ok=True)
    meta = {"effort": EFFORT, "end": END, "tokenizer": TOKENIZER, "groups": [], "n_texts": 0, "prefix_tokens": 0,
            "text_tokens": 0, "max_cells_par3": 0}
    with open(os.path.join(a.out, a.name + ".txt"), "w", encoding="utf-8", newline="\n") as fo:
        for gid in gids:
            rs = groups[gid]
            users = {teacher_user(r) for r in rs}
            if len(users) != 1:
                sys.exit(f"group {gid}: texts with different prefixes")
            p = enc(tok, prefix_text(users.pop()))
            fo.write(f"G {gid}\n{' '.join(map(str, p))}\n")
            g = {"id": gid, "area": rs[0]["area"], "domain": rs[0]["domain"], "prefix_tokens": len(p), "texts": []}
            lens = []
            for r in rs:
                t = enc(tok, r["text"] + END)
                fo.write(f"T {r['id']}\n{' '.join(map(str, t))}\n")
                g["texts"].append({"id": r["id"], "tokens": len(t)})
                lens.append(len(t))
                meta["text_tokens"] += len(t)
            meta["prefix_tokens"] += len(p)
            meta["n_texts"] += len(rs)
            meta["max_cells_par3"] = max(meta["max_cells_par3"], len(p) + sum(sorted(lens)[-3:]))
            meta["groups"].append(g)
    meta["n_groups"] = len(meta["groups"])
    with open(os.path.join(a.out, a.name + ".json"), "w", encoding="utf-8") as fo:
        json.dump(meta, fo, indent=1)
    print(f"{meta['n_groups']} groups, {meta['n_texts']} texts, prefix tokens {meta['prefix_tokens']}, text tokens "
          f"{meta['text_tokens']}, processed with sharing {meta['prefix_tokens'] + meta['text_tokens'] - meta['n_texts']}"
          f", max cells (par 3) {meta['max_cells_par3']} -> {a.out}/{a.name}.txt")


def cmd_student(a):
    """The student's inputs for training: the same groups and texts as `build`, but the prefix without the docs
    (the chat with the task prompt only). Text token ids are identical, so teacher record j matches student
    target j of the same text."""
    tok = tokenizer()
    rows = load_rows()
    groups = {}
    for r in rows:
        groups.setdefault(r["task_id"], []).append(r)
    n_p = n_t = 0
    with open(os.path.join(a.out, "student.txt"), "w", encoding="utf-8", newline="\n") as fo:
        for gid, rs in groups.items():
            p = enc(tok, student_prefix_text(rs[0]["prompt"]))
            fo.write(f"G {gid}\n{' '.join(map(str, p))}\n")
            n_p += len(p)
            for r in rs:
                t = enc(tok, r["text"] + END)
                fo.write(f"T {r['id']}\n{' '.join(map(str, t))}\n")
                n_t += len(t)
    print(f"{len(groups)} groups, student prefix tokens {n_p}, text tokens {n_t} -> {a.out}/student.txt")


E_SEED, E_PER_DOMAIN = 20261202, 10


def cmd_ebuild(a):
    """Check E (prereg/phase2_teacher.md): on screen items, the teacher's per-token NLL of three texts of the same
    task with the same docs prefix: L our model's own answer (screen, condition B, sample 0), D DeepSeek's raw answer
    (API pilot, sample 0, reasoning + content in our format), R the restyled text (restyle pilot round 3, assembled
    as in the S data). Only items where all three exist and are clean (L not capped and no reasoning-budget message,
    D finished with stop, R passed its re-test); E_PER_DOMAIN per domain, drawn with E_SEED."""
    import random
    import screen
    import api_pilot
    import restyle
    items, _ = screen.load_items()
    jl = g0.jl
    lg = {r["id"]: r for r in jl(os.path.join(ROOT, "runs/screen/gen.jsonl")) if r["cond"] == "B" and r["sample"] == 0}
    ls = {r["id"]: r for r in jl(os.path.join(ROOT, "runs/screen/score.jsonl")) if r["cond"] == "B" and r["sample"] == 0}
    dg = {r["id"]: r for r in jl(os.path.join(ROOT, api_pilot.GEN)) if r.get("ok") and r["sample"] == 0}
    rr = {r["id"]: r for r in jl(os.path.join(ROOT, "runs/restyle/r3.jsonl")) if r.get("ok")}
    rs = {r["id"]: r for r in jl(os.path.join(ROOT, "runs/restyle/score_r3.jsonl")) if r["pass"]}
    ok = sorted(i for i in rs if i in rr and i in dg and i in lg and i in ls and dg[i].get("finish") == "stop"
                and not ls[i]["capped"] and not ls[i]["budget_hit"])
    rng = random.Random(E_SEED)
    by_dom = {}
    for i in ok:
        by_dom.setdefault(items[i]["domain"] if "domain" in items[i] else i.split("/")[0], []).append(i)
    pick = []
    for d in sorted(by_dom):
        pick += sorted(rng.sample(by_dom[d], min(E_PER_DOMAIN, len(by_dom[d]))))
    tok = tokenizer()
    os.makedirs(a.out, exist_ok=True)
    meta = {"seed": E_SEED, "per_domain": E_PER_DOMAIN, "eligible": len(ok),
            "eligible_by_domain": {d: len(v) for d, v in sorted(by_dom.items())}, "items": []}
    with open(os.path.join(a.out, "e_input.txt"), "w", encoding="utf-8", newline="\n") as fo:
        for i in pick:
            t = items[i]
            fence = t.get("fence", "python")
            user = g0.WRAP.format(docs=t["docs"], prompt=t["prompt"])
            p = enc(tok, prefix_text(user))
            L = lg[i]["content"]
            if not L.startswith("<|message_model|>"):
                sys.exit(f"{i}: local text does not start with the model tag")
            d = dg[i]
            D = ("<|message_model|><|content_thinking|>" + (d.get("reasoning") or "") + "<|end_message|>"
                 "<|message_model|><|content_text|>" + (d.get("content") or "") + "<|end_message|>")
            code = screen.answer_code(api_pilot.as_content(d), fence)
            R = restyle.assemble(rr[i]["thinking"], code, fence)
            fo.write(f"G screen/{i}\n{' '.join(map(str, p))}\n")
            lens = {}
            for name, s in (("L", L), ("D", D), ("R", R)):
                ids = enc(tok, s + END)
                lens[name] = len(ids)
                fo.write(f"T screen/{i}#{name}\n{' '.join(map(str, ids))}\n")
            meta["items"].append({"id": i, "prefix_tokens": len(p), **lens})
    tot = {k: sum(x[k] for x in meta["items"]) for k in ("prefix_tokens", "L", "D", "R")}
    meta["totals"] = tot
    with open(os.path.join(a.out, "e_input.json"), "w", encoding="utf-8") as fo:
        json.dump(meta, fo, indent=1)
    print(f"{len(pick)} items of {len(ok)} eligible ({meta['eligible_by_domain']}); tokens {tot}, processed "
          f"{sum(tot.values())} -> {a.out}/e_input.txt")


def cmd_checktok(a):
    tok = tokenizer()
    rows = load_rows()
    step = max(1, len(rows) // a.n)
    tmp = os.path.join(ROOT, "data", "teacher", "tmp_tok.txt")
    os.makedirs(os.path.dirname(tmp), exist_ok=True)
    bad = 0
    for r in rows[::step][: a.n]:
        s = prefix_text(teacher_user(r)) + r["text"] + END
        with open(tmp, "w", encoding="utf-8", newline="") as fo:
            fo.write(s)
        out = subprocess.run([TOKENIZE_EXE, "-m", REAL, "-f", tmp, "--ids", "--log-disable", "--no-escape"], capture_output=True,
                             text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1"})
        line = [x for x in out.stdout.splitlines() if x.startswith("[")]
        ref = json.loads(line[-1]) if line else None
        ours = enc(tok, s)
        same = ref == ours
        bad += not same
        print(f"{r['id']}: chars {len(s)} ours {len(ours)} llama.cpp {len(ref) if ref else None} same {same}")
    os.remove(tmp)
    print("all equal" if bad == 0 else f"{bad} differ")
    return 1 if bad else 0


def cmd_checktpl(a):
    import jinja2
    env = jinja2.Environment(extensions=["jinja2.ext.loopcontrols"])

    class Gen(jinja2.ext.Extension):  # the template's {% generation %} block (HF): render its body as is
        tags = {"generation"}

        def parse(self, parser):
            lineno = next(parser.stream).lineno
            body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
            return jinja2.nodes.CallBlock(self.call_method("_r"), [], [], body).set_lineno(lineno)

        def _r(self, caller):
            return caller()

    env.add_extension(Gen)

    def raise_exception(m):
        raise ValueError(m)
    env.globals["raise_exception"] = raise_exception
    tpl = env.from_string(open(TEMPLATE, encoding="utf-8").read())
    r = load_rows()[0]
    user = teacher_user(r)
    got = tpl.render(messages=[{"role": "user", "content": user}], add_generation_prompt=True)
    ok = got == prefix_text(user)
    got2 = tpl.render(messages=[{"role": "user", "content": user}], add_generation_prompt=True, reasoning_effort="high")
    ok2 = got2 == prefix_text(user)
    print(f"prefix equals the chat template's rendering: {ok}; with reasoning_effort=high: {ok2}")
    return 0 if ok and ok2 else 1


def main():
    p = argparse.ArgumentParser()
    s = p.add_subparsers(dest="cmd", required=True)
    b = s.add_parser("build")
    b.add_argument("--out", default=os.path.join(ROOT, "data", "teacher", "s"))
    b.add_argument("--name", default="input")
    b.add_argument("--limit-groups", type=int, default=0)
    c = s.add_parser("checktok")
    c.add_argument("--n", type=int, default=6)
    s.add_parser("checktpl")
    st = s.add_parser("student")
    st.add_argument("--out", default=os.path.join(ROOT, "data", "teacher", "s"))
    e = s.add_parser("ebuild")
    e.add_argument("--out", default=os.path.join(ROOT, "data", "teacher", "e"))
    a = p.parse_args()
    sys.exit({"build": cmd_build, "checktok": cmd_checktok, "checktpl": cmd_checktpl, "ebuild": cmd_ebuild,
              "student": cmd_student}[a.cmd](a)
             or 0)


if __name__ == "__main__":
    main()
