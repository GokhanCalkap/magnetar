# Phase 2, gate G0: does the right documentation in the prompt raise pass@1? (written before the run)

Written 2026-11-29, evening; committed before the run. The model is fixed: the
phase-1 model, file `base-model.gguf` (SHA-256 `5f99edb4...af60`;
a merged model, described in `prereg/README.md`). Nothing is trained here.

## Question
On our model, as served, does the task's documentation in the prompt raise pass@1 on the knowledge-gap dev set,
and is the gain about the right knowledge (not about a longer prompt with API-looking text)? The gain B - A is the
ceiling of what the table can learn from the docs teacher. If it is small, the docs
teacher has nothing to teach and the plan changes before any training is built (the training
model and the training data are only built if G0 passes).

## Items
The 99 **dev** items of `results/phase2_1c/kgap_manifest.json` (Blender 29, Python 25, pandas 25, Django 20). The run
script verifies the manifest first (every item's hash) and stops if anything changed. The 99 held-out items are not
used in any way (not even as placebo docs).

## Conditions (paired: same items, same seeds, same server)
- **A**: the task prompt alone.
- **B**: the task's docs pack, then the task prompt, in the wrapper
  `The following reference documentation may be useful.\n\n<documentation>\n{docs}\n</documentation>\n\n{prompt}`.
- **C (placebo)**: the same wrapper with the docs pack of **another dev task of the same library**, chosen by a fixed
  rule (`scripts/kgap/g0.py placebo`, written to `results/phase2_g0/placebo_map.json` and committed with this file):
  no shared API, none of the task's API names in it (last name, or last two names if the last is under 6
  characters), the closest docs length; length ratio placebo/own docs 0.61 to 1.22, median 1.00.
- All three as one user message, rendered by the server's chat template (`/apply-template`, the GGUF's own template,
  reasoning effort at the template default, as in every earlier test); no system message.

## Generation
- Harness: our raw `/completion` scripts as in all earlier tests (no agent framework).
  `scripts/kgap/g0.py generate`.
- Server: `scripts/mt_server.sh` (the medium profile's flags with three 32K slots, port 8087, raw special tokens), the
  file above; llama.cpp b12815. The regular model server on port 8085 is stopped for the run (the script refuses to start
  otherwise), so no other client shares the GPU.
- Sampling: the serving profile, sent per request, exactly as in the serving-profile test (not published): temperature
  1.0, top-p 1.0, top-k 0, min_p 0.05, reasoning budget 12 288 tokens with the budget message of
  `scripts/sp_options.py`; token cap 16 384; no prompt cache. Seed of sample k = 9000 + k in every condition.
- Samples: **sample 0 for A, B, C; then sample 1 for A, B, C; then sample 2 for A and B only, if sample 1 ends
  before 04:30** (a clock rule, independent of the results; otherwise k = 2 for all). Order: sample-major; within a
  sample the three conditions of an item run together, items in a fixed shuffled order (seed 7).
- Prompt lengths (tokenizer of the model): A 71 to 220 tokens, B 250 to 1 227, C 256 to 1 204; with the cap they fit
  a 32K slot.

## Scoring
- The visible answer (after `<|content_text|>`) is taken; its last ```python block is run by
  `scripts/kgap/harness.py` in the task's runtime (Blender 5.1 background, CPython 3.15, pandas 3.1.1, Django 6.1.3);
  the task's check decides. Code that appears only inside the thinking never counts; no visible answer or no code
  block = fail.
- Checked before this file was committed (`results/phase2_g0/sanity.json`, CPU, all 99 dev items, 495 cases, all
  verdicts as expected): the reference in a well-formed answer passes; the placebo task's reference, the reference
  only inside the thinking, the reference with a syntax error, and an answer with no code block all fail, in all four
  runtimes. The run script repeats this check before the server starts.

## Endpoints and decision (fixed now)
pass@1 of an item in a condition = the mean over its samples; pooled pass@1 = the mean over the 99 items. Intervals:
paired bootstrap over items, resampled within each library (the library mix is fixed by design), 10 000 resamples,
seed 20261129, 2.5 and 97.5 percentiles.
- **Primary: B - A** (pooled).
- **PASS** if all three hold: B - A >= 5 points; the 95 % interval of B - A lies above 0; the 95 % interval of B - C
  lies above 0 (the gain is about the right docs).
- **FAIL** if B - A < 5 points: the docs teacher's ceiling is below the line set by the research.
- **UNCLEAR** if B - A >= 5 points but an interval criterion fails (too few items to tell, or the placebo helps about
  as much). No extension is decided in advance; the author decides (for example new items), and anything added is a
  new prereg.
- Secondary (reported, not part of the decision): B - C and C - A with intervals; per-library results; items where B
  beats A and the reverse; items with A = 0 and B > 0, and with A = 0 and B = 1 (the later knowledge-gap filter);
  tokens per answer, budget hits, capped answers, answers with no code, runs with no verdict from the runtime, per
  condition.

## How strict this is (simulated before the run: `scripts/kgap/g0_power.py`, `results/phase2_g0/power.txt`)
With 99 items, the rule rarely passes by chance (about 1 % with no true gain) but needs a clear gain: in a simple
simulation (bimodal item difficulty, the gain concentrated on a third of the items), the chance to PASS is about
13 to 18 % at a true gain of 5 points, 35 to 45 % at 8, 55 to 70 % at 10, and 90 % or more at 15 (k = 2 for all, or 3/3/2).
So a FAIL or UNCLEAR with B - A between 5 and 10 points is weak evidence against the docs teacher, and is reported as
such; the point estimate and its interval are always reported.

## Stopping rules (fixed now)
- **Interim look, futility only:** after sample 0 is complete for all items and conditions, it is scored; if pooled
  B - A <= 0 the run stops and G0 is FAIL. No early stop for success (the later samples also sharpen the per-item
  filter). The interim result is saved (`results/phase2_g0/interim.json`) and reported.
- Otherwise the run is looked at only for crashes, a broken harness (runs with no verdict from the runtime, errors of
  the server), or answers that stop rendering; such a stop is reported, fixed, and the run resumed (the generator
  skips finished generations); nothing is changed because of the pass rates.

## Time and load (estimate)
Measured before: three 32K slots give about 57 tok/s in total; answers in the serving-profile test were about
1 550 tokens (Blender) and 3 225 on average (competitive coding). At 1 500 to 3 300 tokens per answer: sample 0 or
sample 1 (297 generations each) 2.2 to 4.8 h, sample 2 (198) 1.5 to 3.2 h; scoring a few minutes. Total about 6 to
13 h with sample 2, 4.5 to 10 h without. GPU full (about 11 GB), CPU busy (experts of layers 0-5 and 18-23 on the
CPU), RAM as in the earlier three-slot runs (model file 17.6 GB, read without host buffers). The regular model server is off for the whole run.

## Outputs
Raw generations `runs/g0/gen.jsonl` and per-generation scores `runs/g0/score.jsonl` (local, not in git: they hold
the evaluation items' text); committed: `results/phase2_g0/placebo_map.json`, `sanity.json`, `render_check.json`,
`interim.json`, `summary.json`, and the entry in the result notes, whatever the outcome.

## Amendment 1 (post-hoc, 2026-11-29, 23:03; written after the interim result was known)
After the interim look (sample 0 complete, `results/phase2_g0/interim.json`: B - A = +36.4 points, 95 % interval
[+26.3, +46.5]; B - C = +40.4 [+31.3, +49.5]) the author stopped the run to keep the GPU time for the table itself. This was not in the stopping rules above (there was no early stop for success), so it is marked as a
change made after seeing the result. The decision rule is applied unchanged to the complete sample 0 only
(`g0.py analyze --samples 0`, `results/phase2_g0/summary.json`); the 7 sample-1 generations that had finished when
the run was stopped are kept in the raw file and not scored or used. Why the change cannot have picked a favourable
result: with k = 1 the interval is wider than with more samples, and its lower bound is already more than 20 points
above the 5-point line; more samples could narrow the interval but not plausibly move it below the line. What is
lost: the per-item estimates rest on one sample per condition, so the later knowledge-gap filter (items that fail
without docs and pass with them) is noisier than planned.
