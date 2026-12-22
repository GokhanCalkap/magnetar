# Phase 2, part 3a: the S data pipeline trial (written before the run)

Written 2026-11-30; committed before any API call of the trial. No GPU. Code: `scripts/kgap/s_data.py` (stages),
`scripts/kgap/harness.py` with the sandbox runtimes (`scripts/kgap/runtimes/sandbox.json`, `scripts/kgap/sandbox.py`),
`scripts/kgap/restyle.py` (round-3 recipe, reused unchanged). Fixed beforehand: tasks grounded in the installed
versions' docs and verified in the runtimes; DeepSeek answers restyled to our model; S has a 12 USD cap and 12
sub-areas; DeepSeek-written code runs only in Docker without network.

## Question
What does one kept training text of S cost, end to end, and how many does the 12 USD cap buy? Where does the
pipeline lose tasks or answers, per area? This is a measurement of the recipe, not a comparison: no item here is an
evaluation item, and nothing here is a result about the table.

## Input
- 12 areas: blender, open3d (3d); django, httpx, mcp-py (web); python, rust (languages); postgres, redis (databases);
  yara-x, pe (security); polars (data). Per area: the docs corpus `data/kgap/s/docs/<area>.jsonl` (official text of
  the installed versions, sources and licences in `docs/notes/doc_sources_s_*.md`) and the conventions file
  `scripts/kgap/s_areas/<area>.json`.
- **One task-writing call per area** (`s_data.py plan --run trial --calls 1 --seed 1`): one docs section drawn at
  random (a second one added when the first is under 2 500 characters); 5 tasks per call, so up to 60 tasks.

## Method (fixed now)
1. **Write:** DeepSeek-V4.1-Flash through OpenRouter, pinned to DeepInfra as in the pilots, reasoning effort medium,
   temperature 0.7, `max_tokens` 24 000. The prompt (in `s_data.py`, WRITER) gives the rules, the runtime conventions,
   one existing verified task of the area as a format example (a G0-dev or screen item, never a held-out item), and
   the docs section(s); it asks for tasks about APIs the docs describe as new or changed, each with setup, check,
   reference answer and an outdated answer.
2. **Verify** in the sandbox: a task is kept only if its reference passes, an empty answer fails, its outdated answer
   fails, and its prompt + reference share no 13-gram with any evaluation set (G0 sets, screen sets, the new held-out
   sets in `data/kgap/s/heldout/`).
3. **Answer:** 3 samples per kept task, the docs section(s) in the prompt exactly as in G0 condition B (`g0.WRAP`),
   reasoning effort low, temperature 1.0, `max_tokens` 12 000; the answer's code is run in the sandbox.
4. **Restyle** every passing answer with the restyling pilot's round-3 recipe (reasoning effort none, temperature 0.7,
   `max_tokens` 6 000, one retry on a broken form).
5. **Finish:** the assembled text (thinking + the verified code block) is re-tested in the sandbox and kept only if it
   passes, its thinking is at most 6 000 characters, it has no source phrase (the pilot's production filter:
   `PHRASE_LEAK` plus "documentation", "docs", "the given/provided material", "as shown above") and its prompt +
   thinking + code share no 13-gram with any evaluation set. Kept texts: `data/kgap/s/train/trial.jsonl`; they are
   valid S data (same recipe as the S run).
- Tokens of the kept texts are counted with our model's tokenizer (`tokenizer.json` of the tiny copy, same vocabulary).

## Spending caps (enforced by the script)
Write 0.20 USD, answers 0.25 USD, restyling 0.15 USD; the trial as a whole at most 0.60 USD. Every command also
stops before the S total over all runs reaches 12 USD.

## Stopping rules
- If fewer than 30 % of the written tasks are kept, stop after verification, report per area why, and fix the
  conventions or prompt before any answer call (a new trial run, its own plan).
- If fewer than 50 % of the answers to kept tasks pass, stop after scoring and report before restyling.

## What is reported (`results/phase2_p3a/summary_trial.json`, the result notes)
Calls, tasks parsed / kept and why dropped; answers passing; restyled usable; kept after each filter; tokens of the
kept texts (total, mean, median); cost per stage; cost per kept text and per 1 000 kept tokens; per-area counts.

## Rule for the S size (applied to the measured numbers, then proposed to the author)
More kept tasks affordable = floor(0.85 x (12 USD - all S spending so far) / measured cost per kept task, all
stages); spread over the areas by the domain shares (each domain's share split evenly over its areas), capped by
each area's unused docs sections x 5 x the area's measured keep rate. The S data run needs the author's go-ahead with these
numbers.

## Amendment 1 (2026-12-02, written after trial run `trial` stopped and before run `trial2`)
**What happened in run `trial`:** 12 writing calls (0.0866 USD), 60 tasks parsed; verification kept 17 of 60 (28 %),
under the 30 % stopping rule, so the run stopped after verification (no answer call). Drops: 26 for 13-gram overlap
with an evaluation set, 16 because the reference failed, 1 because the outdated answer passed. Per area kept:
polars 5, yara-x 5, httpx 2, pe 2, python 2, django 1, blender 0, mcp-py 0, open3d 0, postgres 0, redis 0, rust 0.
Records: `runs/s/trial/` (local).
**Why:** (a) almost every overlap was boilerplate, not leaked content: runtime sentences shared by many evaluation
items (for example the postgres "your SQL runs as a superuser in a schema ..." sentence, the rust "do not write a main
function" sentence), the fence sentence joined to the first line of the reference (the prompt and the reference were
hashed as one text), and the example task's preamble, which the writer copied (mcp-py, httpx); (b) all 5 redis
references failed because the planner gave a "what's new" overview alone, which has no exact command syntax, and the
writer guessed it (Redis 8.12 is installed; the commands exist); open3d, pe and blender failures were wrong API use,
which verification is meant to catch.
**Changes (code in `scripts/kgap/s_data.py`, committed with this amendment):**
1. Overlap filter: each field (prompt, reference; in `finish` prompt, thinking, code) is hashed on its own; a 13-gram
   found in 3 or more distinct evaluation items, or in any area's runtime conventions, is boilerplate and ignored.
   Check: every one of the 484 evaluation items is still caught when copied verbatim. Applied offline to run `trial`
   (numbers seen while designing this change): 37 of 60 would be kept.
2. Writer prompt: a rule that the example task shows the format only and its sentences, preamble and code must not be
   copied.
3. Planner: a release-notes section is always paired with an unused guide or reference section of the same area
   (instead of the short-section rule).
**Run `trial2`:** a new plan (`plan --run trial2 --calls 1 --seed 2`; sections used by `trial` are excluded by the
planner), then the method above unchanged otherwise, with the same per-stage caps and stopping rules. The 0.60 USD
cap covers both runs together (so `trial2` may spend at most 0.5134 USD). Unit costs and the S size come from
`trial2`; `trial`'s 0.0866 USD counts as S spending so far. Whether `trial`'s 37 tasks that pass the amended filter
join the S data later is the author's call (they are not answered now).
