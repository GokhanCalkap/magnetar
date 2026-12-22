# Phase 2: per-domain knowledge-gap screen, slot throughput and `n_probs` (written before the run)

Written 2026-11-30; committed before the run. The model is fixed: the
phase-1 model, file `base-model.gguf` (SHA-256 `5f99edb4...af60`).
Nothing is trained here. Code: `scripts/kgap/screen.py` (generalises `scripts/kgap/g0.py` and imports its prompt
wrapper, sampling settings, output split and bootstrap, so prompts are built exactly as in G0), run script
`scripts/kgap/screen_run.sh`.

## Questions
1. **Screen (main part).** In each of the six domains, how much does the task's documentation in the prompt raise
   pass@1 on our model as served? The per-domain gain B - A is what the docs teacher can teach there; it sets the
   proposed domain mix of the teacher data in part 4 (rule below).
2. **Slot throughput (for part 4).** Does the same KV cache split into more, smaller slots give more total tokens per
   second than three 32K slots?
3. **`n_probs` (for part 4).** What does llama-server b12815 return for `n_probs = 32`, is it the model's own
   distribution before sampling, how much mass do 32 tokens hold, and what does it cost in speed and size?

This is a screen, not a gate: there is no pass or fail. Its items choose the data mix, so they are tuning items and
never part of a final comparison (the design notes, evidence rule).

## Items
The 196 items of `results/phase2_p1/screen_manifest.json` (languages 32, 3d 33, web 32, databases 32, security 35,
data 32; all split "screen"). The run script verifies every item's hash first and stops if anything changed. The
G0 set (unit 1c) is not used; Blender, Python 3.13-3.15, pandas 3 and Django already have G0 numbers
(`results/phase2_g0/summary.json`) and are reported beside the screen, not merged into it.

## Conditions (paired: same item, same seed, same server)
- **A**: the task prompt alone.
- **B**: the task's docs pack, then the task prompt, in G0's wrapper
  `The following reference documentation may be useful.\n\n<documentation>\n{docs}\n</documentation>\n\n{prompt}`.
- One user message, rendered by the server's chat template (`/apply-template`), no system message, reasoning effort at
  the template default: as in G0.
- **No placebo condition.** G0 measured it (C - A = -4 points [-12, +4], the result notes): a docs pack of another
  task does not help. Leaving it out saves about a third of the GPU time. Consequence, stated now: B - A here is
  "the docs gain", and its specificity to the right docs rests on G0, not on this run.

## Generation
- Server: `scripts/mt_server.sh` (the medium profile's flags, `-c 98304`, port 8087, raw special tokens), llama.cpp
  b12815, the file above. The regular model server on port 8085 is stopped (the script refuses to start otherwise); Docker
  containers of the screen are stopped during generation (RAM).
- Sampling: the serving profile per request, exactly as in G0: temperature 1.0, top-p 1.0, top-k 0, min_p 0.05,
  reasoning budget 12 288 with the budget message of `scripts/sp_options.py`; token cap 16 384; no prompt cache.
  Seed of sample k = 9000 + k in both conditions.
- **Slots:** 3 (32K each) or 4 (24K each), whichever the slot check below picks by a fixed rule: **np = 4 if its total
  throughput is at least 5 % above np = 3's, else np = 3** (only these two hold the longest prompt plus the 16 384 cap;
  the render check requires prompt + cap <= 24 576 tokens). The number of slots changes only batching, not the
  sampling settings.
- **Samples: k = 1 (sample 0) for A and B**, 392 generations. Reason: the screen sets a coarse domain mix; part 4
  writes new tasks, so per-item precision on these items is not needed; G0's items were mostly all-or-nothing, so more
  samples narrow per-domain intervals only a little. **Option, decided by the author before the start, not after
  any result:** k = 2 (`SAMPLES=0,1`), sample 1 run after sample 0 is complete. Whatever is run, the analysis uses
  only samples complete for every item and both conditions.
- Order: sample-major; within a sample both conditions of an item run next to each other, items in a fixed shuffled
  order (seed 7), so the domains are spread over the run.

## Scoring
- The visible answer (after `<|content_text|>`) is taken; code inside the thinking never counts; no visible answer or
  no code block = fail. Python tasks: the last ```python / ```py / bare block (G0's rule, unchanged). Other fences:
  `harness.extract_code` (the last block tagged with the task's fence or an alias such as ```js or ```ts, else the
  last block of any tag). The block is run by `scripts/kgap/harness.py` in the task's runtime and the task's check
  decides.
- Checked before this file was committed (`results/phase2_screen/sanity.json`, CPU with the Docker containers up,
  all 196 items, **945 cases, all verdicts as expected**): the reference in a well-formed answer passes, also with the
  fence's alias tag; the task's old-API answer fails (179 items); the reference only inside the thinking fails; an
  answer with no code block fails. The run script requires this file with no wrong verdict and refuses to start if
  the scoring or run code differs from the committed version.
- Scoring runs after generation, with the server stopped and the Docker containers started
  (helper scripts), then stopped again.

## Endpoints (fixed now)
pass@1 of an item in a condition = the mean over its samples. Per domain: pass@1(A), pass@1(B), **B - A** with a 95 %
bootstrap interval over items (10 000 resamples, seed 20261129, as G0); pooled B - A with items resampled within each
domain. Also per domain: items failing without docs (A = 0), items with A = 0 and B > 0 (docs-fixable gaps), items
with B = 0 (docs do not help), tokens per answer, budget hits, capped answers, answers with no code, runs with no
verdict from the runtime, failure classes (exception names). Per sub-area (e.g. `web/mcp-py`): the same counts and a
smoothed gap rate (A = 0 and B > 0 items + 1) / (n + 2), advisory only (2 to 13 items each).

**Rule that turns the gaps into proposed data weights (fixed now).** Shares of the domain part of the part-4 teacher
data (general-coding guard data, about 20 %, is set apart):

    w_d = 0.5 / 6 + 0.5 * max(B-A_d, 0) / sum over domains of max(B-A, 0)      (uniform if no gap is positive)

Half is split evenly, so no domain of general agentic use drops out on a 32-item screen; half follows the measured
gap. The result is a proposal beside the start weights (22/18/18/14/14/14 %); the author decides the mix. The mix inside a domain is not set by this run.

**Flags (fixed now), carried into part 4:** a domain with pass@1(B) < 50 % (the docs teacher is weak there: part 4
needs hints or verified reference solutions); a domain whose B - A interval includes 0 (small gap: floor weight
only); a domain with more than 5 % of its runs without a verdict from the runtime (harness problem: fix, re-score,
report).

## Slot-throughput check (fixed now)
Before the screen, at `-c 98304` for every setting (the KV cache size stays the same, so VRAM does not grow), with
np = 3, 4, 6 and 8 (slots of 32K, 24K, 16K, 12K): two rounds of np concurrent requests, each a B prompt of the screen
set (fixed shuffle, seed 11) generating exactly 1 536 tokens (`ignore_eos`, no reasoning budget so every request
has the same length, otherwise the serving profile). Measured: total generated tokens / wall time per round
(prompt processing included), per-stream speed, prompt-processing speed (`results/phase2_screen/slots.json`). Used
here only for the np rule above; for part 4 it is reported, and part 4's prereg picks its slot count (its answers
with docs are short: G0's B answers averaged 928 tokens, so 12K or 16K slots may suffice there).

## `n_probs` check (fixed now)
With np = 3, on three screen items (fixed shuffle, seed 13), B prompt, serving profile, seed 4242, up to 2 048
tokens: one request without and one with `n_probs = 32, post_sampling_probs = false` (the server then returns the
softmax of the raw logits over the whole vocabulary, before temperature, min_p and the budget sampler:
`tools/server/server-common.cpp`, `get_token_probabilities`). **Criteria:** 32 entries per generated token, sorted;
the 32 probabilities sum to at most 1; the first position's probabilities equal those of a request with min_p 0 and
no budget (max |difference| < 1e-4 in log-probability), i.e. they do not depend on the sampler. **Reported:** mass held
by the top 32 (mean, 10th percentile, minimum), the sampled token's rank, entries for special tokens, whether the
text is the same with and without `n_probs`, the speed with and without, the response size per token (for part 4's
storage estimate), and with a 128-token budget the ranks of the forced budget-message tokens (part 4 must know
whether to mask them). A failed criterion does not stop the screen; it is reported and part 4 plans around it
(`results/phase2_screen/nprobs_check.json`).

## Stopping rules (fixed now)
- No interim look at the results; nothing is changed because of pass rates. The run is looked at only for crashes,
  a broken harness (runs without a verdict, server errors) or answers that stop rendering; such a stop is reported,
  fixed and the run resumed (the generator skips finished generations).
- If the author stops the run: a complete sample 0 is analysed as planned; an incomplete sample 0 is not analysed
  (domains would be unevenly covered) and the run is resumed later.

## Time and load (estimate)
G0's sample 0 measured 297 generations, 662 149 tokens in 3 h 17 min (about 56 tok/s over three slots); A answers
averaged 2 727 tokens, B 928. At those averages the screen is 196 x (2 727 + 928) = about 0.72M tokens = **about 3.6 h**
at k = 1; answers in the new domains may be longer or shorter, so 3 to 5 h. Checks before it: server starts (about
20 s each, five starts), render, `n_probs` (about 10 min), slots (about 25 min). Scoring after it: Docker start, about
10 min. **Total machine time: about 4.5 h (range 4 to 6 h) at k = 1; about 8 h (7 to 11 h) at k = 2.** GPU full
(about 11 GB of 12), CPU busy (experts of layers 0-5 and 18-23 on the CPU), RAM as in G0;
the regular model server off for the whole run.

## Outputs
Raw generations `runs/screen/gen.jsonl` and scores `runs/screen/score.jsonl` (local, not in git: they hold the items'
text); server logs `runs/screen/server_np*.log`; committed: `results/phase2_screen/sanity.json`,
`render_check.json`, `nprobs_check.json`, `slots.json`, `summary.json`, and the entry in the result notes, whatever
the outcome.
