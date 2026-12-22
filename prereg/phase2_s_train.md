# Phase 2: training the S table and evaluating it on held-out tasks (written before any GPU step of this part)

Written 2026-12-02 (evening); committed before the GPU checks of 2026-12-03. Fixed beforehand: the S
result is published whether positive or negative; the architecture's working name is Engram-Loop. Code: `table/qmodel.py`, `table/module.py`, `table/export_gguf.py`, `scripts/table/train_s.py`,
`scripts/table/check_1d.py`, `scripts/table/check_patch.py`, `scripts/kgap/s_eval.py`, `scripts/kgap/s_eval_run.sh`,
the llama.cpp patch `patches/llama.cpp-engramloop.diff` (against tag b12815).

## Question
Does a hashed n-gram table, trained afterwards for the frozen phase-1 model by privileged self-distillation (teacher =
the same model with the docs in context, `prereg/phase2_teacher.md`) and read at the loop entry, raise pass@1 on
held-out library/API tasks **without docs in the prompt**?

## What is already checked (CPU, before this file; `results/phase2_1d/`)
- `QModel` (the GGUF's quantised weights dequantised on the fly) equals the dense PyTorch model on the tiny model with
  the real formats: logits KL 3e-15, top-1 100 %; table gradients through it equal the dense model's (relative error
  at most 7e-5).
- The llama.cpp patch without a table is bit-identical to b12815 (3 231 positions). With a trained tiny table, patched
  llama.cpp and PyTorch agree as closely as they do without a table (mean |delta target log-prob| 0.0012 with the
  table, 0.0018 without; top-1 98.3 % vs 98.1 %; both NLLs move from 12.2528 to 12.2627). The first pass bound written
  into `check_patch.py` (1e-3, 99 %) was set before the no-table baseline was measured and is too strict for the CPU
  engine's own rounding (activations quantised to q8 in its matmuls); the check is judged against that baseline.
- The training loop on the tiny model: validation KL falls (8.12 -> 7.95 in 8 steps), save and resume work.

## GPU checks on 2026-12-03, in this order (each stops the part if it fails)
1. **Real-model check (1d):** `check_1d.py real`: QModel (bf16, GPU) reads the 9 test texts with their docs prefix;
   its target log-probs and top-32 against teachercap's CPU records. Bounds as the Kaggle GPU-vs-CPU check: mean
   |delta target log-prob| <= 0.05, top-1 >= 97 %, mean top-32 KL <= 0.01.
2. **Speed:** `check_1d.py speed` at sequence 1024, batch 2 and 4, table attached; tokens per second and peak memory.
   The training budget below is set from this number.
3. **Patch on the real model:** a table trained for 20 steps, exported, read by the patched llama.cpp (CPU
   teachercap) and by PyTorch on one test group; the gap must not exceed 1.5 x the same gap without the table.

## Training (arm "table")
- Data: the S texts (3 336 texts, 1 198 945 target tokens) with the student prefix (the chat without the docs,
  `prep.py student`); teacher records from Kaggle run 2 (`data/teacher/s/teacher_s.*`). 5 % of the tasks (by a hash
  of the task id) are a validation split for the training curve only; they are not evaluation items.
- Loss: cross-entropy of the student's full log-softmax against the teacher's top-32 renormalised (KL plus a
  constant), averaged over target tokens; thinking and answer tokens alike.
- Table: 12 columns (2-, 3-, 4-grams x 4 hash heads), 2^20 rows per head, 64 dims (about 805M row values, 1.6 GB as
  bf16), DeepSeek-compatible hash, read head with a context gate (bias starts at -4) and a zero-initialised value
  projection, kernel-1 convolution (a per-channel scale, so llama.cpp needs no state), attached at the output of
  layer 5. Rows: row-wise Adagrad, lr 0.03; head: AdamW, lr 1e-3, no weight decay. 4 096 tokens per step
  (length-bucketed, padded), seed 20261203.
- Length: 2 epochs if the measured speed allows it within 8 hours of training; otherwise as many whole steps as fit
  in 8 hours (at least 1 epoch; if 1 epoch does not fit, stop and ask the author). Validation every 100 steps.
- The checkpoint evaluated is the one with the lowest validation KL. If validation KL has not fallen by at least 1 %
  of its start value after 1 epoch, the table is still evaluated (the result will tell), and this is reported.

## Not in this run (stated limits)
- No reader LoRA and no LoRA-only comparator in this first run (the planned release date; the LoRA arm needs an
  export path to llama.cpp's LoRA format). The comparison is table vs the same model without the table (the simplest
  alternative). A LoRA comparator follows in the next update.
- Check E (`prereg/phase2_teacher.md`, Amendment 2): the restyled texts are further from our model's own text than
  raw DeepSeek text. The student is trained on those contexts; this is a known weakness of S.

## Evaluation
- Items: 164 held-out items (`s_eval.py items`): G0's held-out split for blender (29), django (20), python (25),
  never used to choose anything, and the 90 held-out items of the new areas (10 each: httpx, mcp-py, open3d, pe,
  polars, postgres, redis, rust, yara-x), written for evaluation only. 13-gram dedupe against these sets was applied
  to the S data (`prereg/phase2_s_run.md`).
- Arms: **base** (the phase-1 GGUF) and **table** (the same GGUF plus the table, written by `export_gguf.py`), both on
  the patched llama.cpp build, the screen's server settings (three slots, `-c 98304`, serving sampling, reasoning
  budget 12 288), condition A (prompt without docs), one sample per item (seed 9000, G0's first seed), the screen's
  answer extraction and harness (Docker must run for the sandbox items; it is started after generation).
- **Primary result:** the paired pass@1 difference table - base over the 164 items, with a 95 % bootstrap interval
  over items (10 000 resamples, seed 20261203).
  - **Positive** if the difference is above 0 and the interval's lower end is above 0.
  - **Harmful** if the interval's upper end is below 0.
  - **Inconclusive** otherwise. With 164 items and one sample, only a gain of roughly 6-8 points or more can show as
    positive; a smaller real gain would read as inconclusive. This is said in every report of the result.
- Secondary (reported, no decision): per area; tokens per answer; reasoning-budget hits; the validation curve.
- Guard (if the GPU day allows after the primary arms; reported as not run otherwise): the phase-1 round-1 code set
  (40 tasks, `prereg/phase1_r1.md`) for base and table, to show that general coding does not get worse.

## Time (estimate; the GPU checks set the training part)
Checks 1-3 about 1 h; training up to 8 h; evaluation about 2-2.5 h per arm (164 x about 2 700 tokens at about
55 tokens/s over three slots); export about 10 min. The regular model server stays stopped the whole time.

## Amendment 1 (2026-12-02, evening; before any training or evaluation run)
**GPU checks 1-3 done and passed** (`results/phase2_1d/`): (1) QModel (bf16, GPU) vs llama.cpp CPU records on the 9
test texts: mean |delta target log-prob| 0.039, top-1 98.7 %, mean top-32 KL 0.0033; (2) training speed with the
training forward `table/fastfwd.py` (exact against the reference: hidden states equal, gradients to 1e-7,
`check_fastfwd.json`), all experts streamed from host RAM, NVFP4 dequantisation made 12x faster (bit-equal):
184 tokens/s at 4 096 tokens per step (peak 9.0 GB), about 150 tokens/s on real padded batches; (3) a table trained
for 20 steps on the 30 groups of Kaggle run 1b and exported: llama.cpp vs PyTorch gap 0.0341 with the table and 0.0318
without (ratio 1.07, bound 1.5); the table moves NLL by -0.027 (llama.cpp) and -0.030 (PyTorch). That short run also
gave the first training curve: validation KL 0.152 -> 0.129 in 20 steps (`mini30_train_log.jsonl`; 30 groups only,
not an evaluation).

**Training length:** 2 epochs fit (about 1.85M padded tokens per epoch at about 150 tokens/s: about 3.4 h per epoch).
All arms: 4 096 tokens per step, 2 epochs, seed 20261203, the same data order and validation split.

**Arms (trained in this order, one at a time on the local PC):**
1. **table**: as above (2-, 3-, 4-gram keys).
2. **lora**: no table; a LoRA of rank 32, alpha 32, on the attention projections (q, k, v, o) of layers 6-23 (every
   layer after the table's site, all three loop passes share it), AdamW lr 2e-4; exported to llama.cpp's LoRA format
   (`table/export_lora.py`) and loaded with `--lora`. Question: does an ordinary adapter trained on the same signal
   give the same gain?
3. **control**: the table of arm 1 with unigram keys (`--keys unigram`: every column hashes the current token only;
   same rows, heads, read path, training; in llama.cpp the same code with the earlier tokens' multipliers 0).
   Question: does the gain come from the n-gram context?

**Evaluation (all on the local PC, the same patched build and server settings, so the arms differ only in the
weights):** condition A, **3 samples per item** (seeds 9000, 9001, 9002) for base, table, lora and control; the item
score is the mean over its samples. Extra, not part of the decisions: base with docs in the prompt (condition B,
1 sample, the ceiling), and the general-coding guard (phase-1 round-1 set, 40 tasks, base and table, 1 sample).
Kaggle may run the extras.

**Claims and their rules** (paired over the 164 items, 95 % bootstrap interval over items, 10 000 resamples, seed
20261203):
- "Engram-Loop raises held-out pass@1": table - base, lower end > 0 (the primary result; "harmful" if upper end < 0).
- "more than an ordinary adapter on the same signal": table - lora, lower end > 0; "comparable" if the interval
  contains 0; "less" if the upper end < 0.
- "the n-gram context carries the gain": table - control, lower end > 0.
- Every comparison is reported with its interval whatever it shows; no claim is made where its rule is not met.

## Amendment 2 (2026-12-02, 19:37; before any training step counted: the first launch at 19:31 was stopped after 3 steps to add this rule and restarted from step 0)
**Training length, all arms (replaces "2 epochs" of Amendment 1):** at most 2 epochs. The first epoch always runs in
full. After it, training stops early when validation (every 100 steps, the same 5 % split) has stopped helping:
- a validation counts as a new best only when its KL is at least 0.2 % (relative) below the best so far;
- **stop** when 2 validations in a row gave no new best (checked at the end of epoch 1 and at every validation in
  epoch 2), or at once when a validation in epoch 2 is more than 1 % above the best (overfitting);
- `train_s.py --patience 2 --min-gain 0.002 --worse-stop 0.01` (the defaults); the stop and its reason are written to
  `log.jsonl`.
The checkpoint evaluated is still the one with the lowest validation KL. The 3 steps of the stopped launch
(validation KL at step 0: 0.2221; 145-153 tokens/s, peak 9.0 GB, as measured in check 2) are kept in
`runs/s_train/_stopped_table_1931/` and not used.

**Extras on Kaggle:** the general-coding guard (base and table) and the docs ceiling (base, condition B) may run
on Kaggle's T4 x2 with the same patched llama.cpp source, GGUFs and settings; this is stated in every report of them.

## Amendment 3 (2026-12-02, 19:40; before any extra is run): how the extras run
- **Where:** on the local PC after the main pipeline (`scripts/s_extras.sh`), not on Kaggle: the docs-ceiling
  prompts are short (mean about 500-600 tokens in G0 and the screen) and the guard is 40 short tasks, so both together
  take about 2-3 GPU hours, less than moving the table and the patched build to Kaggle would cost.
- **Guard:** the phase-1 round-1 code set (`data/devsets/r1_coding.jsonl` 20 + `r1_debug.jsonl` 20), 1 sample, seed
  1000, the serving profile (min_p 0.05, reasoning budget 12 288), 16 384-token cap, base GGUF vs table GGUF on the
  same patched build and server flags as the held-out evaluation; scored by `scripts/r1_score.py`. Reported as pass
  counts per arm and the paired difference over the 40 tasks. Reading: "no sign of harm" if table passes at least as
  many tasks as base minus 2; a larger drop is reported as a possible cost. 40 tasks cannot show small effects; this is
  said with the numbers.
- **Speed and memory (descriptive, no claim rule):** `llama-completion`, 512 generated tokens after the 5K and the
  32K prompt of `runs/merge/`, base vs table, 2 repeats each, the evaluation's flags (`-ub 512`, experts of layers 0-5
  and 18-23 on the CPU); prompt and generation tokens per second, peak VRAM, and the buffer sizes llama.cpp prints.
  The held-out runs' own per-answer speeds (three slots) are reported beside them.
