# Prereg: retriever v0 on the screen set (knowledge injection, step 2 of the design notes)

Written 2026-12-03 (night), before any generation with retrieved docs.

## Question
Does realistic retrieval from the docs we already have, put in the prompt before the model reasons, keep a large
part of the gain that the hand-picked ("oracle") docs pack gives? On the screen set the oracle pack raised pass@1 from
35.7 % (A, no docs) to 80.6 % (B), +44.9 points [+36.7, +52.6] (`results/phase2_screen/summary.json`, sample 0).

## Items and comparators
- The 196 screen items (`results/phase2_p1/screen_manifest.json`; tuning items, never used for a claim about the
  frozen 164 held-out items, which this work does not read).
- A and B are the **saved** sample-0 answers of the 2026-11-30 screen (`runs/screen/score.jsonl`); only R is generated
  now, with the same server (`scripts/mt_server.sh`, llama.cpp b12815, 3 slots, `-c 98304`), the same settings
  (serving sampling, min_p 0.05, reasoning budget 12 288, seed 9000), G0's wrapper, answer extraction and harness
  (`scripts/kgap/screen.py`, imported unchanged by `scripts/inject/screen_retr.py`). Known difference: the run date and
  server state; batching across slots is not bit-reproducible, so A, B and R are each one sample.

## Retriever v0 (`scripts/inject/retriever.py`, frozen by this commit)
- Store: (1) the 608 upstream docs sections of the installed versions in the 12 S areas (`data/kgap/s/docs/`), cut
  into 2 804 chunks of at most 1 500 characters; (2) the 196 screen docs packs as notes.
  **Leave-own-out:** an item's own pack is never retrievable for it, so the store holds the upstream docs and notes
  written for other tasks, as a card store written without seeing the task would.
- Query = the task prompt. Libraries named in the prompt (fixed patterns) select the candidates; BM25 over code-aware
  tokens ranks them; up to 4 chunks within 4 500 characters, in rank order. Empty retrieval -> the prompt alone.
- The contexts are built before the run (`runs/screen_retr/contexts.jsonl`, out of git like the docs; SHA-256 and the
  chunk ids per item committed in `results/inject_retr_v0/`); the run script aborts if they differ.
- **Tuning disclosure:** the budget (3 000 / 4 500 / 6 000 characters) was chosen on the screen items with an offline
  proxy that needs no model (share of each item's `apis` names that appear in the retrieved text,
  `results/inject_retr_v0/proxy.txt`); 4 500 was kept (0.305 vs 0.261 at 3 000 and 0.311 at 6 000). The proxy reads the
  items' metadata; the retriever itself sees only the prompt. Nothing was tuned on model answers.

## What the proxy already says (written before the run)
Upstream docs exist only for 12 of the screen's 45 libraries. On the 52 items of those libraries ("covered") the
retrieved text holds 0.65 of the API names (the oracle pack itself 0.87); on the other 144 items ("uncovered") only
0.18 (sibling notes only). The expected outcome is therefore a clear gain on covered items and a small one on
uncovered items. This expectation is not evidence.

## Criteria (paired over items, bootstrap 10 000 resamples within domains, seed 20261129, as in the screen)
- **Primary (all 196 items):** kept fraction = (R - A) / (B - A). **Pass** if the point estimate is >= 0.5 (the
  plan's signal). Reported with the interval of R - (A + B) / 2 (>= 0 is the same rule; "clearly passes" if its lower
  end > 0, "clearly fails" if its upper end < 0), and the intervals of R - A and R - B.
- **Secondary (descriptive, same rule):** covered (52) and uncovered (144) items separately; per domain.
- Also reported: R pass@1, mean prompt and answer tokens, capped answers, budget hits, empty retrievals.
- **Reading:** a pass on covered items with a fail on uncovered items says retrieval works where the store covers the
  library and that coverage (the cards of step 3) is the work; a fail on covered items says retrieval quality or
  context noise is the problem, to be looked at before cards are written.

## Run
- `bash scripts/inject/screen_retr_run.sh > runs/screen_retr/run.log 2>&1` (GPU about 1.75 h at the screen's measured
  speed: 392 generations took 3.5 h), then Docker up, `screen_retr.py score --workers 4`, `screen_retr.py analyze`
  -> `results/inject_retr_v0/summary.json`; Docker stopped after.
- One sample; no interim look; no stopping rule beyond a crash (a crash is resumed, the generate step is resumable).
