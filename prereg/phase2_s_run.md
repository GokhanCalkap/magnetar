# Phase 2, part 3a: the S data run (written before the run)

Written 2026-12-02, after the trial (`prereg/phase2_s_trial.md`, Amendment 1; results in the result notes) and
before any step of this run. No GPU. Fixed beforehand: the domain mix; the licence rules; tasks grounded in the
installed versions' docs and verified in the runtimes; DeepSeek answers restyled to our model (the AI coding
assistant that runs the pipeline writes no training text); a 12 USD cap for all S API data. The run needs the author's go-ahead with the numbers below.

## Question
Build the S training data: verified tasks in the 12 areas, DeepSeek answers that pass in the sandbox, restyled to our
model's format and filtered as in the trial. This is data production, not a test; the S table's own prereg (part 5)
decides how it is judged.

## Changes against the trial's method (code in `scripts/kgap/s_data.py`, committed with this file)
Seen in the trial: after Amendment 1 the remaining overlap drops were still boilerplate (the mcp-py server sentence
in only 2 evaluation items, the fixed fence sentence joined to its neighbours), and the writer kept copying its
example's wording, which was an evaluation item.
1. **Overlap filter:** a 13-gram in **2** or more distinct evaluation items is boilerplate (was 3); the fixed fence
   sentence ("Put the code in a single ```x code block.") is removed before hashing. Unchanged: fields hashed on
   their own, conventions ignored, every evaluation set (G0, screen, held-out). Check: all 484 evaluation items are
   still caught when their prompt is copied; 19 references shorter than 40 words are not caught on their own, the
   same as with the threshold 3 (a 13-gram filter cannot see them; their prompts are caught).
2. **The writer's example is a verified training task** of the same area, never an evaluation item
   (`s_data.py examples --runs trial2,trial` -> `data/kgap/s/examples.jsonl`; rule: kept tasks whose 3 answers all
   passed first, then the shortest). Copied wording then stays inside the training data.
3. **mcp-py conventions** state the server sentence the checks need ("Using the official MCP Python SDK 2.3 (package
   `mcp`), create a server object named `mcp` with the server name ..."), so it counts as convention text.
4. **Writer `max_tokens` 32 000** (postgres' trial2 call stopped at 24 000 with no tasks).
5. **Reuse of the trial's tasks:** `s_data.py refilter` re-applies the filter to the trial records (the sandbox
   outcomes do not change); offline this keeps **42 of 60 (`trial`) and 30 of 55 (`trial2`), 72 tasks**, every area
   represented. They are answered, restyled and finished in their own runs (`trial`, `trial2`) with the same
   commands; trial2's 18 already answered tasks are not answered again.
6. **Size rule, area with keep rate 0:** uses the pooled rate (not needed with the measured rates below).

## Size (the trial prereg's rule on measured numbers)
Measured (trial2 costs; keep rates of trial + trial2 under the filter above, postgres' empty call counted as 5
written): pooled keep rate 0.60; per area blender 0.5, django 0.8, httpx 0.5, mcp-py 1.0, open3d 0.4, pe 0.3,
polars 1.0, postgres 0.5, python 0.4, redis 0.4, rust 0.6, yara-x 0.8. Costs: 0.00746 USD per writing call, 0.00103
per kept task for 3 answers, 0.00214 per kept task for restyling; **0.00566 USD per kept task, all stages.**
Remaining under S_CAP: 11.767 USD; reuse costs 0.171 USD (54 tasks not yet answered). Rule: floor(0.85 x (11.767 -
0.171) / 0.00566) = **1 740 more kept tasks**; spread by the domain shares (each domain's share split evenly over its areas),
capped by each area's unused sections x 5 x keep rate. The section caps bind in 8 areas, so the plan is:

| area | calls | expected kept tasks |
|---|---|---|
| blender | 56 | 140 |
| open3d | 26 | 52 |
| django | 28 | 112 |
| httpx | 27 | 68 |
| mcp-py | 23 | 115 |
| python | 45 | 90 |
| rust | 50 | 150 |
| postgres | 51 | 128 |
| redis | 56 | 112 |
| yara-x | 35 | 140 |
| pe | 45 | 68 |
| polars | 46 | 230 |
| **total** | **488** | **about 1 404** |

With the 72 reused tasks: about 1 476 tasks, about 4 340 texts, **about 1.63M tokens** at the trial's 2.94 texts per
task and 375 tokens per text (the aim was about 1.7M). Expected cost **about 8.3 USD**; about 3.3 USD of the S cap
stay unspent. The domain shares come out below the plan where sections run out (3d about 13 %, data about 16 %, web about
20 %); a second call on the same section is not used in S.

## Procedure
Run `s1`; `plan --run s1 --calls 0,blender=56,open3d=26,django=28,httpx=27,mcp-py=23,python=45,rust=50,postgres=51,
redis=56,yara-x=35,pe=45,polars=46 --seed 3` (sections used by the trial runs are excluded). Then for `s1`:
write, verify, answer, score, restyle, finish, summary, the trial's settings otherwise unchanged (effort medium /
low / none, temperatures 0.7 / 1.0 / 0.7, 3 answers, `max_tokens` 32 000 / 12 000 / 6 000). The reuse: `refilter`
then answer, score, restyle, finish for `trial` and `trial2`.

**Stage 1 (gate):** the first writing pass covers a quarter of the planned calls of every area (per area the first
ceil(calls / 4) in plan order, 126 calls: `write --run s1 --cap 1.00 --fraction 0.25`), then verify, answer
(`--cap 0.50`), score. Go on only if the
pooled keep rate is at least 0.45 and at least 80 % of the answers pass; otherwise stop and report per area (a
failing area may be dropped from the rest of the run, the others go on; dropping is reported).
**Stage 2:** the rest of the calls (`write --cap 3.00`), verify, answer (`--cap 1.30`), score, then restyling
(`--cap 3.40`), finish and summary.

## Spending caps (enforced by the script)
s1 write 4.00 USD, s1 answers 1.80 USD, s1 restyling 3.40 USD; reuse (answers + restyling) 0.30 USD; **the run at
most 9.50 USD**, and every command stops before all S spending reaches 12 USD.

## What is reported (`results/phase2_p3a/summary_s1.json`, the result notes)
As in the trial: per stage and per area counts and drops, cost per stage, kept texts and tokens (total, mean,
median, per area and domain); the reuse's counts; the domain shares reached against the plan. Kept texts go to
`data/kgap/s/train/{s1,trial,trial2}.jsonl` (out of git).

## Amendment 1 (2026-12-02, after `plan`, `refilter` and `examples`, before any paid step)
- `refilter`: `trial` keeps 42 of 60, `trial2` 30 of 55 (as computed offline). `examples` picked a training task for
  all 12 areas (11 from `trial2`, postgres from `trial`); no area falls back to an evaluation item.
- **The plan has 403 calls, not 488:** the size computation assumed one section per call, but the planner pairs a
  release-notes section and a short section with a second section, so the section caps allow fewer calls (blender 47,
  open3d 24, django 28, httpx 21, mcp-py 23, python 27, rust 45, postgres 42, redis 43, yara-x 35, pe 38, polars 30).
  Expected at the measured keep rates: **about 1 172 new kept tasks**, with the 72 reused about 1 244 tasks, about
  3 660 texts, **about 1.37M tokens**; expected cost about 3.0 (write) + 3.7 (answers, restyling) + 0.17 (reuse)
  = **about 6.9 USD**. The caps above stay. Stage 1 is 105 calls (`--fraction 0.25`).
- Not done in S (author's call after the run): a top-up with the about 4.8 USD left, for example a second writing call
  on the long sections asking for different APIs.

## Amendment 2 (2026-12-02 04:40, during stage 2, before restyling; no method change)
- Stage 1 gate passed: keep 0.61 (311 of 510), answers 891 of 933 pass (95.5 %). Stage 2 ran: writing 2.2259 USD
  (403 calls in all, 1 966 tasks parsed), verification kept **1 185 of 1 966 (0.60)**, answers 0.9150 USD
  (3 555 answers). s1 so far: write 3.03 USD, answers 1.22 USD; all S spending 4.48 USD.
- **Docker Desktop failed during `score`** (the machine ran short of memory; the background shell was also
  stopped): 2 009 of 3 555 answers have the result "no result line: docker create failed", which says nothing about the
  answer; of the 1 546 scored normally, 1 456 pass (94.2 %). After that, a plain `docker run` hung.
- The chain was stopped by hand at the start of the trial reuse answers (54 answer rows written for `trial`, about
  0.025 USD; the command resumes).
- Procedure for the rest: restart Docker Desktop; keep a copy of `runs/s/s1/answer_score.jsonl`, drop only the rows
  whose error starts with "no result line: docker create failed" (they are sandbox failures, not answer failures) and
  run `score --run s1` again with fewer workers (4); then the rest of stage 2 unchanged (reuse for `trial` and
  `trial2`, restyling `--cap 3.40`, finish, summary). Caps unchanged.

## Amendment 3 (2026-12-02 morning, after the rescoring, before restyling; no method change)
- Docker Desktop was restarted (with `wsl --shutdown`; it had grown to about 9 GB with about 3.5 GB of RAM free).
  The copy before rescoring is `runs/s/s1/answer_score.before_rescore.jsonl`. The 2 009 rows were scored again with
  4 workers: 1 963 pass. One row came back with another sandbox failure ("no result line"), so it was dropped and
  scored again the same way (it passed). No sandbox failure is left in any run's score file.
- Restyled texts whose form was still broken after the one retry (s1 117, `trial` 3) were not retried again. The
  prereg allows one form retry, so they are simply dropped.
