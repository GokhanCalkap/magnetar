# Phase 2, part 3b / part 4: teacher probabilities for the S data on Kaggle (written before the Kaggle runs)

Written 2026-12-02; committed before any Kaggle run of this part. Fixed beforehand: the training texts are DeepSeek's
verified answers, restyled; our model with the docs in context gives the targets by reading them; teacher
probabilities are computed on Kaggle's free T4 x2; the full run starts only after its measured speed is known; the
5.4 USD left of the S budget is not spent. No local GPU is used. Code: `tools/teachercap/teachercap.cpp`, `scripts/teacher/prep.py`, `scripts/teacher/check.py`,
`scripts/kaggle/teacher/run.py`.

## What is computed
For every token of every S training text, the teacher's log-probability of that token and its **top-32 tokens with
log-probabilities** (log-softmax over the full vocabulary of 200 058). Teacher = the phase-1 model
(`base-model.gguf`, SHA-256 `5f99edb4...af60`), llama.cpp b12815, reading:
- **prefix**: the model's chat template with the default effort (system "Thinking effort level: 0.9"), then the user
  message `g0.WRAP(docs, prompt)`, exactly as in G0, the screen and the S answers (checked equal to the GGUF's template
  rendered with jinja2, `prep.py checktpl`); no BOS (the GGUF has `add_bos_token` false);
- **text**: the training text as stored (thinking + answer in the template's format) plus
  `<|content_model_end_sampling|>`, the token the template puts after each assistant message (so the student also
  learns to stop).
Input: 1 220 groups (tasks), 3 336 texts, 2 895 666 prefix tokens, 1 198 945 target tokens
(`data/teacher/s/input.json`). The prefix is processed once per group and its cache copied to each text
(`llama_memory_seq_cp`), one text at a time (`-par 1`): **4 091 275 tokens processed** in all.

## Checks done on the local CPU before this file (`results/phase2_teacher/`)
- Tokenizer: `tokenizer.json` (HF tokenizers) gives the same ids as llama.cpp's `llama-tokenize` on the real GGUF for
  12 of 12 rendered texts (`prep.py checktok --n 12`).
- Tiny random model (`models/tiny2/tiny-real.gguf`, CPU, f32 cache), 3 groups / 9 texts:
  shared prefix with `-par 1` is **bit-identical** to re-processing prefix + text for every text (`--noshare`);
  `-par 3` (several texts in one batch) differs slightly, growing along the text (max 0.0086 in target log-prob),
  so it is **not used**; teachercap's top-32 and target log-probs match a log-softmax computed in Python from
  `tools/logitcap`'s full logits to 1e-6, top-1 and top-32 sets 100 % equal.
- Real model on the CPU (3 groups / 9 texts): shared vs `--noshare`, see the result note at the end of this file.

## Kaggle run 1: GPU correctness, speed, check E (hard limit 1.5 h, own deadline 75 min)
Settings for every step unless stated: placement A of the speed test (`-ts 6,43`, the coda's experts on CUDA0 with
`-ot "blk\.(2[0-3])\.ffn_.*_exps.*=CUDA0"`; the loop core with all three passes on one card), flash attention on,
KV cache f16, `-c 8192` (S) or `-c 20480` (E; its longest prefix + raw DeepSeek text is 18 773 tokens), `-par 1`.
1. **GPU vs CPU** on the 3 test groups (`data/teacher/test/in3.txt`) against the local CPU output
   (`data/teacher/test/real_share`). Passes if: mean |delta target log-prob| <= 0.05, top-1 agreement >= 97 %, mean
   top-32 KL <= 0.01, and per-token NLL within 1 % (relative). CPU and CUDA kernels round differently; these bounds
   allow that (the speed test's perplexity gap was 0.12 %) but not a wrong cache, position or template.
   **If it fails: stop, keep the outputs, report to the author.**
2. **Speed**: the first 40 S groups at `-ub 512`, the next 40 at `-ub 1024`; tokens processed per second from the
   tool's log. The full run uses `-ub 1024` only if it is at least 5 % faster, else 512. These 80 groups' records are
   kept but the full run recomputes them (a determinism check: the same groups at the same `-ub` must agree within
   the step-1 bounds).
3. **Check E: does the restyled text fit our model?** (the perplexity check planned in the design notes).
   On 60 screen items (10 per domain, seed 20261202, from the 154 where all three texts exist and are clean;
   `prep.py ebuild`, `data/teacher/e/e_input.json`), the teacher's per-token NLL with the same docs prefix of:
   **L** our model's own answer (screen, condition B, sample 0; not capped, no reasoning-budget message),
   **D** DeepSeek's raw answer (API pilot, sample 0, reasoning + content in our format), **R** the restyled text
   (restyle pilot round 3, assembled as in the S data). 35 002 prefix + 48 183 L + 245 360 D + 43 755 R tokens.
   Reported: token-weighted NLL per condition; per-item paired differences R - L and D - L with 95 % bootstrap
   intervals over items (10 000 resamples, seed 20261202). L is the model's own sample at temperature 1, so its NLL
   is about the model's entropy, the natural floor.
   - **"Fits"** if the mean paired difference R - L is less than half of D - L (restyling removes more than half of
     the gap to the model's own text).
   - **"Does not fit"** otherwise. E does not block part 4 (the targets come from the teacher whatever the text is),
     except: **if NLL(R) >= NLL(D), stop before the full run and report to the author.**

## Kaggle run 2: the full teacher pass (part 4; only after the author has seen run 1's speed)
All 1 220 groups, settings of run 1 with the chosen `-ub`. Estimated at 220-300 tokens/s: about 4 to 5 hours
(hard limit 11.5 h, own deadline 11 h; a stopped run resumes from its index). Checks after the run: every text has as
many records as target tokens; per-domain NLL summary; the 80 groups of run 1 agree within the step-1 bounds.
Output: `teacher_s.rec.bin` (1 + 64 words per target token, about 312 MB) and `teacher_s.index.txt`, copied to
`data/teacher/s/` (out of git); summaries to `results/phase2_teacher/`.

## Data on Kaggle
The inputs (token ids of the S texts and of the E texts, `teachercap.cpp`) are uploaded as a **private** Kaggle
dataset.

## Result note: real model on the CPU (before this file was committed)
3 groups / 9 texts of the S data (`data/teacher/test/in3.txt`), CPU only, KV f16: the shared prefix with `-par 1` is
**bit-identical** to `--noshare` (3 231 target positions, every target log-prob and top-32 equal;
`results/phase2_teacher/real_cpu_par1_vs_noshare.json`). Per-token NLL of these restyled texts with the docs in
context: 0.568. Speed on the local CPU: 9 718 tokens in 214 s with sharing, 22 710 in 492 s without (logs in
`results/phase2_teacher/`). These outputs (`data/teacher/test/real_share.*`) are the CPU reference of Kaggle step 1.

## Amendment 1 (2026-12-02, during Kaggle run 1; criteria unchanged)
Run 1a (`results/phase2_teacher/kaggle_run1a/live_log.txt`) queued 1 h 40 min, then ran: download and compile fine;
**step 1 passed** with flash attention on (3 231 positions: mean |delta target log-prob| 0.037, top-1 agreement
98.5 %, mean top-32 KL 0.0035, NLL 0.56794 vs CPU 0.56793, relative 1.4e-5). But it processed only **66 tokens/s**
(9 718 tokens in 148 s), near the local CPU (45), far under the 220-300 expected from the speed test's
llama-bench (348 at pp512 with flash attention left on `auto`). Likely cause: forcing flash attention on, which T4
may not support for this model's attention, so that op runs on the CPU. At that speed the speed step would have run
past the hard limit before check E, so the run was stopped to save quota.
Changes for run 1b: (1) a new first step **fa_probe**: the first test group with `-fa auto`, `off` and `on`; the
fastest setting is used for every later step (the run logs llama.cpp's placement lines once per setting);
(2) step 1 (GPU vs CPU) is repeated with that setting, same bounds; (3) the speed step uses 15 + 15 groups instead
of 40 + 40; (4) check E gets the tool's own deadline (a stopped E keeps its finished items; the analysis uses items
with all three texts); (5) teachercap logs the time spent in prefix decode, text decode and top-K. The full run
uses the setting chosen here.

## Amendment 2 (2026-12-02, after Kaggle run 1b, before run 2; author's decision)
Run 1b (`results/phase2_teacher/kaggle_run1b/`): **fa_probe** showed the slowness of run 1a was a one-time CUDA
start-up cost of the first process (116 s in the first prefix decode; Amendment 1's flash-attention guess was
wrong): after it, `on` 288, `off` 197 tokens/s on one group, `on` chosen. **Step 1 passed** with `on` (the same
numbers as run 1a). **Speed:** `-ub 512` 276.8, `-ub 1024` 342.6 tokens/s (15 groups each) -> `-ub 1024` for the
full run, estimated 3.3 h. **Check E: "does not fit", and the stop rule fired**: token-weighted NLL L 0.364, D 0.588,
R 0.657; R - L 0.343 [0.305, 0.380], D - L 0.287 [0.256, 0.319]. An exploratory split written after the result
(`scripts/teacher/e_explore.py`, `e_explore.json`; not preregistered) gives thinking-part NLL L 0.47, D 0.62,
R 0.90, and on the first 500 thinking tokens L 0.47, D 0.75, R 0.97, with the teacher's top-32 entropy about the same
(0.52-0.57): the restyled thinking is less predictable to our model than DeepSeek's raw thinking, also at equal
length; answer (code) tokens are easy in all three (NLL 0.01-0.04).
The author, told this, chose to **start the full run** with the restyled texts: the targets are the teacher's
distributions whatever the text, training uses KL to them, and E is recorded as a known weakness of the S data that
the S training prereg must take into account. Run 2: `MODE = "run2"`, `-ub 1024`, flash attention on, no probe.
