# Prereg: table + reader LoRA, stage 0 (CPU only): key recurrence, joint trainer, merge path

Written and committed before any of the
measurements below run. No GPU, no API money, no held-out items, no Docker. The coding assistant reads no
training text, answer text or thinking text: the scripts print only aggregate numbers.

## Part 1: key recurrence

**Question.** Can a key family bring the right next token from *other* training tasks to a gap position of a new
task often enough for a table to carry facts across tasks?

**Probes (positions where a table should act).**
- **P1 (primary): the v2 gap positions.** The 144 v2 tasks (`runs/v2mini/tasks.json`, 12 per area), contexts = the
  base model's own no-docs answers (`runs/v2mini/student.txt`), records `runs/v2mini/teacher.*` and `base.*`. Gap rule
  exactly as `scripts/table/v2_onpolicy.py cmd_targets`: teacher top-1 probability >= 0.6, teacher top-1 != base
  top-1, the teacher's top-1 piece is a name piece (`^[A-Za-z_][A-Za-z0-9_]{2,}$`) that occurs in the task's
  verified texts (1 080 positions expected). The correct token y = the teacher's top-1.
- **P2 (secondary): name positions in the screen's passing docs answers** on the screen libraries that are S areas
  (postgres, polars, redis, open3d, rust, yara -> yara-x, httpx, mcp-py, pe, blender-gn -> blender): condition B,
  sample 0, passed (`runs/screen/gen.jsonl`, `score.jsonl`); every position whose next token is a name piece by the
  same regex; y = that token. Screen items are tuning items (never trained on).

**References (what a table could have learned).**
- **R-text(n):** the verified training texts (`data/kgap/s/train/*.jsonl`) of n tasks per area, the probe's own task
  always excluded. n in {12, 25, 50, all}; each subset contains the v2 tasks, the rest drawn with seed 20261204.
- **R-gap:** the gap positions of the other v2 tasks (the strict on-policy reference at 12 tasks per area; P1 only).

**Key families**, taken at the input position before the predicted token, over token ids passed through the S
hasher's token map (`runs/s_train/table/ckpt_best/hasher.json`: whitespace variants merged, case kept). Keys are exact
token tuples (hash collisions are not counted: an upper bound for a hashed table).
- K1: the last token (unigram control).
- K0-2, K0-3, K0-4: the last 2 / 3 / 4 tokens; **K0** = any of them.
- **KP (name path):** chain tokens are tokens whose text, without leading whitespace, matches `^[A-Za-z0-9_.:]+$`.
  If the last token is not a chain token, it is kept as a one-token tail (for example `(`). Then walk back over chain
  tokens; a chain token whose text starts with whitespace is included and ends the walk; at most 12 tokens in all.
  If no chain token precedes the tail, KP is undefined at that position (counted as not recurring; coverage reported).
- **KP-lib, K0-lib:** the same keys salted with the task's area (an inference-time library tag would be needed).
- **K-mix:** KP or K0-2 or K0-3 (the plan's proposed head mix).

**Metrics** (per probe, family, reference):
- cov: share of positions where the key is defined.
- **rec:** share of positions whose (key, y) pair occurs in the reference.
- **maj:** share of positions where y has the highest count (ties allowed) among the next tokens after that key in
  the reference.
- **conf:** over positions whose key occurs in the reference, the mean share of the key's occurrences followed by a
  token other than y.
- For unions (K0, K-mix): rec = any member recurs; maj reported twice: "any" (any member's majority is y, optimistic)
  and "specific" (the most specific recurring member decides; order KP, K0-4, K0-3, K0-2).
- 95 % intervals for P1 rec and maj at R-text(all) by bootstrap over tasks (2 000 resamples).

**Decision rule (from the plan).**
- **Pass:** a family without a library tag (KP, K0, K-mix) reaches **rec >= 30 %** on P1 against R-text(all), with
  **conf < 50 %**.
- **Kill:** no family, lib-salted ones included, reaches 20 %. Then the hashed-key table cannot carry facts to new
  tasks at this data scale: stop the n-gram table and discuss a learned-query memory or KV memory tokens with the author.
- **Between 20 and 30 %, or only a lib-salted family passes:** go on with the trainer and merge parts, and say so
  plainly; the author decides on stage 1.
- Reported with every number: R-text is a proxy (a table learns from on-policy gap positions, not from the texts);
  R-gap is the strict number at 12 tasks per area; the growth from n = 12 to all is the evidence for larger data.

## Part 2: joint trainer (tiny model, CPU)
`scripts/table/train_s.py --arm table_lora` extended: reader LoRA on q/k/v/o of the loop core (layers 6-17 on the
real model; the tiny model's loop core), table dropout with the base target at share p (default 0.3), a general
anchor share, an allowed-row mask (rows outside the set are exactly zero and get no update), the K-path key heads in
the hasher. Checks, all on the tiny model:
1. With the table switched off, the student forward equals the forward with no table module at all (bit-exact), and
   with the LoRA's B = 0 it equals the base forward.
2. Gradients are finite and non-zero for rows (allowed only), head and LoRA after one step; disallowed rows stay 0.
3. Save and resume give the same next-step loss (to float tolerance).
4. A K-path hasher reproduces the Python reference key ids (and, if a llama.cpp path is built later, bit-equal ids).

## Part 3: merge path (tiny model, CPU, `CUDA_VISIBLE_DEVICES=-1`, `-dev none`)
Export the reader LoRA (`table/export_lora.py`), merge into the tiny GGUF with `scripts/merge_lora_v2.py` (`--dense
f16` and `--dense sr`), export the table (`table/export_gguf.py`). Compare per-token log-probs on a few tiny texts:
(merged + table) vs (base + `--lora` + table) vs PyTorch. Pass: merged vs `--lora` mean |delta logp| within 1.5x the
engine's own PyTorch-vs-llama.cpp gap on the same texts; and the table still loads and changes the output with the
LoRA present (the LoRA must not attach to table tensors).

## Stop
Stop at the end of part 1 if the kill rule fires, and report.
