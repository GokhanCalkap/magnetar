"""Restyling pilot (prereg/phase2_restyle_pilot.md): rewrite DeepSeek's verified answers into our model's
format and style; the code is copied, never rewritten.

usage (run from the repository root):
  restyle.py run [--round 1] [--workers 8]   API calls -> runs/restyle/r<round>.jsonl (resumable; spending cap)
  restyle.py score [--round 1]               assemble, re-test, measure -> results/phase2_restyle/summary_r<round>.json
  restyle.py review [--round 1] [--n 20]     side by side with our model's own answers -> runs/restyle/review_r<round>.md
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import random
import re
import statistics
import sys
import threading
import time
import urllib.error

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import api_pilot  # noqa: E402
import g0  # noqa: E402
import harness  # noqa: E402
import screen  # noqa: E402

RUNS = "runs/restyle"
RES = "results/phase2_restyle"
CAP_USD = 1.00
LOCAL_GEN, LOCAL_SCORE = "runs/screen/gen.jsonl", "runs/screen/score.jsonl"
EXAMPLES = ["databases/postgres-uuidv7-default", "languages/rust-hashmap-disjoint-mut",
            "data/sklearn-target-encoder-cv", "languages/node-error-iserror"]
LOCAL_MEDIAN, LOCAL_P90 = 1668, 4119      # our model's passing condition-B thinking, characters (part 2)
LEAK = re.compile(r"(?i)\b(docs?|documentation|documented|reference|rewrit\w*|deepseek|the reasoning|the given|provided)\b")

GUIDE = """You rewrite the private reasoning of one model into the thinking of a specific target model, so that it reads \
exactly as if the target model had written it while solving the task on its own.

How the target model thinks (follow it closely; see the real examples below):
- Terse, telegraphic English. Short sentences, often without subject or articles: "We need answer code.", "Need \
ensure exact API.", "Use X.", "Good.", "Fine."
- It starts by stating what it must produce, then works through the requirements one by one, deciding each API call \
or construct and checking edge cases the task mentions.
- Brief self-checks are normal ("Actually ...", "Let's recall ...", "Probably fine."), but no long detours.
- It may write short code fragments inline, never the whole final program.
- It ends with a short note on the output form, e.g. "Final only code block." or "Code single python block."
- Length follows the difficulty of the task: usually 600 to 2500 characters, never more than 4000.

Hard rules:
- Use only facts, names and API details that appear in the task, in the material shown to you, or in the final code. \
Do not add any API, parameter or claim that is not there. Keep every step that the final code depends on.
- State facts directly as the model's own knowledge. Never mention documentation, docs, a reference, notes, a \
rewrite, another model, "the reasoning" or anything that was "provided" or "given" to you.
- Do not contradict the final code; the thinking must lead to exactly that code.
- Output only the thinking text: no tags, no headings, no final code block, nothing before or after it."""


# Round 2 (prereg: guide revised after round 1, which gave too-short texts and, in 107 of 172, the final code instead
# of a thinking): the output goes between tags, code blocks are forbidden, each task gets a length target, and an
# answer that breaks the form is asked for once more.
GUIDE2 = GUIDE.replace(
    "- It may write short code fragments inline, never the whole final program.",
    "- It may mention a call or a one-line fragment inline in plain text, but it never writes a code block and never "
    "the final program: the final code is attached after the thinking automatically.").replace(
    "- Output only the thinking text: no tags, no headings, no final code block, nothing before or after it.",
    "- Output format: the thinking text between <thinking> and </thinking>, nothing else. No ``` code blocks inside.\n"
    "- Length: aim for about {target} characters (this task's size); stay between {lo} and {hi}.")
DS_MEDIAN = 8179                          # median DeepSeek reasoning length on these answers, characters

# Round 3 (prereg Amendment 1): drafting key lines inline is allowed (our model does it), the length is a firm range,
# and referring to documentation or any source is forbidden in so many words.
GUIDE3 = GUIDE2.replace(
    "- It may mention a call or a one-line fragment inline in plain text, but it never writes a code block and never "
    "the final program: the final code is attached after the thinking automatically.",
    "- It often drafts the key lines of the solution inline in plain text while deciding them (\"Let's craft: ...\"), "
    "and may put a draft in a short code block, but most of the text is reasoning in prose: the final code is "
    "attached after the thinking automatically.").replace(
    "- Output format: the thinking text between <thinking> and </thinking>, nothing else. No ``` code blocks inside.",
    "- Output format: the thinking text between <thinking> and </thinking>, nothing else.").replace(
    "- Length: aim for about {target} characters (this task's size); stay between {lo} and {hi}.",
    "- Length: this task needs about {target} characters of thinking. Write at least {lo} and at most {hi} characters; "
    "shorter texts are rejected. Spend the length on the real decisions: each requirement, the exact API names and "
    "arguments, the edge cases, a quick check of the result.").replace(
    "- State facts directly as the model's own knowledge.",
    "- State facts directly as the model's own knowledge; never write phrases such as \"docs say\", \"documentation "
    "says\", \"according to\", \"as documented\" or \"the reference\".")
PHRASE_LEAK = re.compile(r"(?i)\b(docs?|documentation)\s+(says?|said|notes?|mentions?|states?|examples?|describes?|"
                         r"shows?)\b|according to|as documented|\bthe reference\b|deepseek|the other model|"
                         r"the (given|provided) reasoning")


def target_len(reasoning):
    t = int(LOCAL_MEDIAN * (max(len(reasoning or ""), 1) / DS_MEDIAN) ** 0.5)
    return max(600, min(3500, t))


def parse_output(text, code, rnd=2, target=None):
    """Round 2+: the text between the tags; None if the form is broken. Round 2: no tags, a code block, under 200
    characters, or more than half of the final code's lines copied. Round 3 (Amendment 1): the copy rule only when
    under 400 characters of other text remain, and a text under 0.6 times its target is broken too."""
    m = re.search(r"<thinking>(.*?)</thinking>", text or "", re.S)
    if not m:
        return None
    th = m.group(1).strip()
    lines = [l.strip() for l in code.splitlines() if len(l.strip()) > 12]
    copied = [l for l in lines if l in th]
    if len(th) < 200:
        return None
    if rnd == 2 and ("```" in th or (lines and len(copied) > 0.5 * len(lines))):
        return None
    if rnd >= 3:
        # Amendment 2: code blocks inside the thinking are allowed (our model writes them in 41 of 196 thinking
        # texts); the text is broken only if under 400 characters remain outside code blocks and copied code lines
        rest = re.sub(r"```.*?(```|$)", "", th, flags=re.S)
        for l in copied:
            rest = rest.replace(l, "")
        if len(rest.strip()) < 400:
            return None
        if target and len(th) < 0.6 * target:
            return None
    return th


def load_examples(items):
    gen = {r["id"]: r for r in g0.jl(LOCAL_GEN) if r["cond"] == "B" and r["sample"] == 0}
    out = []
    for i in EXAMPLES:
        think, ans = g0.split(gen[i]["content"])
        out.append(f"### Example task\n{items[i]['prompt']}\n\n### The target model's thinking\n{think.strip()}\n\n"
                   f"### Its answer\n{ans.strip()}")
    return "\n\n".join(out)


def user_message(items, examples, i, api_rec, code, fence, rnd=1):
    t = items[i]
    if rnd >= 3:
        tg = target_len(api_rec.get("reasoning"))
        guide = GUIDE3.format(target=tg, lo=int(tg * 0.8), hi=int(tg * 1.4))
    elif rnd == 2:
        tg = target_len(api_rec.get("reasoning"))
        guide = GUIDE2.format(target=tg, lo=int(tg * 0.6), hi=int(tg * 1.5))
    else:
        guide = GUIDE
    return (f"{guide}\n\n# Real examples of the target model\n\n{examples}\n\n# Now the task to work on\n\n"
            f"## Task\n{t['prompt']}\n\n## Material available while solving (API facts; do not mention it)\n{t['docs']}\n\n"
            f"## The other model's reasoning (raw; rewrite it, keep only what leads to the final code)\n"
            f"{api_rec.get('reasoning') or ''}\n\n## Final code (fixed; the thinking must lead to exactly this)\n"
            f"```{fence}\n{code}```\n\nWrite the target model's thinking for this task now.")


def sources():
    items, _ = screen.load_items()
    gen = {r["id"]: r for r in g0.jl(api_pilot.GEN) if r.get("ok") and r["sample"] == 0}
    sc = {r["id"]: r for r in g0.jl(api_pilot.SCORE) if r["sample"] == 0}
    ids = sorted(i for i in gen if sc.get(i, {}).get("pass") and i not in EXAMPLES)
    codes = {i: screen.answer_code(api_pilot.as_content(gen[i]), items[i].get("fence", "python")) for i in ids}
    return items, gen, ids, codes


def cmd_run(a):
    items, gen, ids, codes = sources()
    examples = load_examples(items)
    os.makedirs(RUNS, exist_ok=True)
    path = f"{RUNS}/r{a.round}.jsonl"
    done = {r["id"] for r in g0.jl(path) if r.get("ok")}
    spent_all = sum((r.get("usage") or {}).get("cost") or 0.0 for p in os.listdir(RUNS) if p.endswith(".jsonl")
                    for r in g0.jl(f"{RUNS}/{p}"))
    state = {"spent": spent_all, "stop": False}
    lock = threading.Lock()
    jobs = [i for i in ids if i not in done and (not getattr(a, "ids", "") or i in a.ids.split(","))]
    print(f"{len(jobs)} jobs, restyling spent so far {spent_all:.4f} USD", flush=True)

    def run(i):
        if state["stop"]:
            return
        fence = items[i].get("fence", "python")
        msg = user_message(items, examples, i, gen[i], codes[i], fence, a.round)
        if a.round >= 2:
            msg = msg.replace("Write the target model's thinking for this task now.",
                              "Write the target model's thinking for this task now, between <thinking> and </thinking>.")
        body = {"model": api_pilot.MODEL, "max_tokens": 6000, "temperature": 0.7, "seed": 1,
                "messages": [{"role": "user", "content": msg}],
                "reasoning": {"effort": "low" if a.round == 1 else a.effort}, "usage": {"include": True},
                "provider": api_pilot.PROVIDER}
        rec = {"id": i, "round": a.round, "form_retries": 0, "cost_total": 0.0}
        for attempt in range(5):
            try:
                r = api_pilot.req("POST", "/chat/completions", body)
                if "error" in r:
                    raise RuntimeError(json.dumps(r["error"])[:300])
                m = r["choices"][0]["message"]
                content = (m.get("content") or "").strip()
                rec["cost_total"] += (r.get("usage") or {}).get("cost") or 0.0
                th = content if a.round == 1 else parse_output(content, codes[i], a.round,
                                                               target_len(gen[i].get("reasoning")))
                if th is None and rec["form_retries"] < 1:
                    rec["form_retries"] += 1
                    body = dict(body, messages=body["messages"] + [
                        {"role": "assistant", "content": content},
                        {"role": "user", "content": "That breaks the required form. Give only the thinking between "
                                                    "<thinking> and </thinking>, in plain text with no code block and "
                                                    "without the final program."
                                                    + (f" It must be at least {int(0.8 * target_len(gen[i].get('reasoning')))}"
                                                       " characters long." if a.round >= 3 else "")}])
                    continue
                rec.update(ok=th is not None, thinking=th or "", raw=content, finish=r["choices"][0].get("finish_reason"),
                           provider=r.get("provider"), usage=dict(r.get("usage") or {}, cost=rec["cost_total"]),
                           **({} if th is not None else {"error": "form broken after retry"}))
                break
            except (urllib.error.HTTPError, urllib.error.URLError, RuntimeError, TimeoutError, KeyError) as e:
                rec.update(ok=False, error=(e.read().decode() if isinstance(e, urllib.error.HTTPError) else str(e))[:300])
                time.sleep(5 * (attempt + 1))
        with lock:
            with open(path, "a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            state["spent"] += (rec.get("usage") or {}).get("cost") or 0.0
            state["stop"] = state["spent"] >= CAP_USD
            print(f"{time.strftime('%H:%M:%S')} {i} ok={rec['ok']} chars={len(rec.get('thinking', ''))} "
                  f"total={state['spent']:.4f} {rec.get('error', '')[:100]}", flush=True)

    with cf.ThreadPoolExecutor(a.workers) as ex:
        for f in [ex.submit(run, j) for j in jobs]:
            f.result()
    print("STOPPED_AT_CAP" if state["stop"] else "RUN_DONE", f"{state['spent']:.4f} USD", flush=True)


def assemble(thinking, code, fence):
    code = code if code.endswith("\n") else code + "\n"
    return ("<|message_model|><|content_thinking|>" + thinking + "<|end_message|><|message_model|><|content_text|>"
            f"```{fence}\n{code}```<|end_message|>")


NAME = re.compile(r"`([^`\n]{2,80})`|\b([A-Za-z_][\w]*(?:\.[A-Za-z_][\w]*)+)\b")


def unknown_names(text, source):
    out = set()
    for m in NAME.finditer(text):
        n = (m.group(1) or m.group(2)).strip()
        # inline code: check its identifiers; plain dotted names: check the whole name
        parts = re.findall(r"[A-Za-z_][\w]*(?:\.[A-Za-z_][\w]*)*", n) if m.group(1) else [n]
        for p in parts:
            if len(p) > 2 and p not in source and p.split(".")[-1] not in source:
                out.add(p)
    return sorted(out)


def cmd_score(a):
    items, gen, ids, codes = sources()
    recs = {r["id"]: r for r in g0.jl(f"{RUNS}/r{a.round}.jsonl") if r.get("ok")}

    def one(i):
        t = items[i]
        fence = t.get("fence", "python")
        raw = assemble(recs[i]["thinking"], codes[i], fence)
        res = harness.run(t, screen.answer_code(raw, fence))
        src = "\n".join([t["prompt"], t["docs"], gen[i].get("reasoning") or "", gen[i].get("content") or ""])
        th = recs[i]["thinking"]
        return {"id": i, "pass": bool(res["ok"]), "error": res.get("error"), "chars": len(th),
                "unknown": unknown_names(th, src), "leaks": sorted({m.group(0).lower() for m in LEAK.finditer(th)}),
                "phrase_leaks": sorted({m.group(0).lower() for m in PHRASE_LEAK.finditer(th)}),
                "target": target_len(gen[i].get("reasoning")),
                "has_fence": "```" in th, "finish": recs[i].get("finish"),
                "cost": (recs[i].get("usage") or {}).get("cost")}

    ready = [i for i in ids if i in recs]
    with cf.ThreadPoolExecutor(a.workers) as ex:
        rows = list(ex.map(one, ready))
    with open(f"{RUNS}/score_r{a.round}.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    ch = sorted(r["chars"] for r in rows)
    med, p90 = statistics.median(ch), ch[int(0.9 * (len(ch) - 1))]
    n = len(rows)
    out = {"round": a.round, "n_expected": len(ids), "n_restyled": n, "usable_share": n / len(ids),
           "c1_pass_share": sum(r["pass"] for r in rows) / n,
           "c2_median_chars": med, "c2_p90_chars": p90, "c2_max_chars": ch[-1],
           "c2_median_ratio_to_local": med / LOCAL_MEDIAN, "c2_p90_ratio_to_local": p90 / LOCAL_P90,
           "c3_share_with_unknown_names": sum(bool(r["unknown"]) for r in rows) / n,
           "c4_texts_with_leak_words": sum(bool(r["leaks"]) for r in rows),
           "c4_texts_with_leak_phrases": sum(bool(r["phrase_leaks"]) for r in rows),
           "phrase_leaks": {r["id"]: r["phrase_leaks"] for r in rows if r["phrase_leaks"]},
           "median_chars_to_target_ratio": statistics.median(r["chars"] / r["target"] for r in rows),
           "texts_with_code_fence": sum(r["has_fence"] for r in rows),
           "cost_usd": sum(r["cost"] or 0 for r in rows), "cost_per_text": sum(r["cost"] or 0 for r in rows) / n,
           "failed": [r["id"] for r in rows if not r["pass"]],
           "unknown_names": {r["id"]: r["unknown"] for r in rows if r["unknown"]},
           "leaks": {r["id"]: r["leaks"] for r in rows if r["leaks"]}}
    out["criteria"] = {"1 all pass": out["c1_pass_share"] == 1.0,
                       "2 length": 0.67 <= out["c2_median_ratio_to_local"] <= 1.5 and out["c2_p90_ratio_to_local"] <= 1.5
                       and ch[-1] <= 6000,
                       "3 grounded (<= 5 % with unknown names)": out["c3_share_with_unknown_names"] <= 0.05,
                       "4 no leaks": (out["c4_texts_with_leak_phrases"] if a.round >= 3
                                      else out["c4_texts_with_leak_words"]) == 0}
    os.makedirs(RES, exist_ok=True)
    json.dump(out, open(f"{RES}/summary_r{a.round}.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k not in ("unknown_names", "leaks")}, indent=1))


def cmd_review(a):
    items, gen, ids, codes = sources()
    recs = {r["id"]: r for r in g0.jl(f"{RUNS}/r{a.round}.jsonl") if r.get("ok")}
    loc = {r["id"]: r for r in g0.jl(LOCAL_GEN) if r["cond"] == "B" and r["sample"] == 0}
    pick = sorted(random.Random(3).sample(sorted(recs), min(a.n, len(recs))))
    with open(f"{RUNS}/review_r{a.round}.md", "w", encoding="utf-8") as f:
        for i in pick:
            lt, la = g0.split(loc[i]["content"])
            f.write(f"# {i}\n\n## Task\n{items[i]['prompt']}\n\n## Our model's own thinking ({len(lt)} chars)\n{lt}\n\n"
                    f"## Restyled DeepSeek thinking ({len(recs[i]['thinking'])} chars; DeepSeek raw "
                    f"{len(gen[i].get('reasoning') or '')} chars)\n{recs[i]['thinking']}\n\n## Code (DeepSeek, verified)\n"
                    f"```\n{codes[i]}```\n\n---\n\n")
    print(f"{len(pick)} items -> {RUNS}/review_r{a.round}.md")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "score", "review"):
        s = sp.add_parser(name); s.add_argument("--round", type=int, default=1)
        s.add_argument("--workers", type=int, default=8 if name == "run" else 4)
        if name == "review":
            s.add_argument("--n", type=int, default=20)
        if name == "run":
            s.add_argument("--effort", default="none", help="reasoning effort from round 2 on")
            s.add_argument("--ids", default="", help="only these items (a smoke test)")
    a = ap.parse_args()
    {"run": cmd_run, "score": cmd_score, "review": cmd_review}[a.cmd](a)
