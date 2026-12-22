# Prereg: table + reader LoRA, stage 1: Test O and the reader oracle (author's PC GPU)

Plan: the design notes stage 1; diagnosis and Test O: the design notes
§4. Run on the local PC.
Committed before any GPU work. Code: `scripts/table/stage1.py`, `scripts/table/stage1_run.sh`. Results in
`results/phase2_tl_stage1/`.

**Question.** Can the frozen loop of our model, with a trained reader LoRA, use knowledge that reaches it only
through the loop-entry state (the output of layer 5, where the table sits)? A table can at best write what the
model's own prelude writes when the docs are in its context (the "oracle"). If a reader cannot use even that on new
tasks better than a LoRA alone, the loop-entry table cannot work, and the road stops here. A pass is necessary, not
sufficient: the table must then also learn to write such states from its keys (stage 2).

## Items, texts, positions
- **Evaluation items (new tasks, never trained on):** the screen set (`runs/screen/score.jsonl`, sample 0): the 96
  items that docs move from fail to pass ("gap items") and the 62 items that pass both ways ("both-pass", for harm).
- **Texts:** the base model's own saved no-docs answers (`runs/screen/gen.jsonl`, condition A, sample 0), tokenised
  as `"<|message_model|>" + content`, cut at 3 500 tokens. Prompts rendered as in the S training data
  (`scripts/teacher/prep.py` `prefix_text`, effort 0.9): student = the task prompt; teacher = `g0.WRAP` with the
  item's docs pack; placebo = `g0.WRAP` with the docs pack of another screen item of the same library sharing no API
  and none of its API names (G0's rule; same domain if the library has no candidate).
- **Gap positions:** answer positions where the teacher (T)'s top-1 has p >= 0.6, differs from Z's top-1, and is a
  name piece (`^[A-Za-z_][A-Za-z0-9_]{2,}$`) that occurs in the item's reference answer or docs pack. y = T's top-1.
- All forwards in PyTorch (`table/qmodel.py` + `table/fastfwd.py`, bf16 on the GPU), so no engine floor between
  conditions.

## Conditions
- **Z**: no docs. **T**: docs in the full context.
- **P** (prelude oracle): the loop and coda run on the student sequence; at the answer positions the loop-entry state
  and the prelude's block states come from layers 0-5 run on the teacher sequence (docs + prompt + answer); at the
  prompt positions from Z. **P-placebo**: the same with the placebo docs.
- **L** (loop-only control): T, with the answer positions' loop-entry states replaced by Z's.
- **F** (steering control): Z plus, at every answer position, the mean of (P - Z) loop-entry difference over the
  *other* gap items of the same domain.
- **Readers** (rank-16 LoRA on q/k/v/o of the loop core, layers 6-17, alpha 32, AdamW 2e-4, 2 epochs, seed 20261204)
  trained on the 144 v2 tasks (`runs/v2mini`: base no-docs answers; targets `target.*` = the docs teacher's
  sharpened top-32 at the 1 080 gap positions, the base's own top-32 elsewhere):
  - **R-P**: trained with the P loop-entry states of the training texts (teacher prefix from `teacher_in.txt`).
  - **R-Z** ("LoRA alone"): the same data, targets, steps and settings, with the plain Z states.
  Evaluated on the screen items as **R-P with P states**, **R-P with Z states** (the zero-table analogue: the reader
  without its signal), **R-P with P-placebo states**, and **R-Z with Z states**.

## Metrics (every one against Z = 0)
- **G(X)** = sum over gap positions of [log p_X(y) - log p_Z(y)] / sum of [log p_T(y) - log p_Z(y)] (gap recovery).
- flip(X): share of gap positions where X's top-1 = y.
- non-gap KL(T || X) on T's top-32 (renormalised) over non-gap answer positions of the gap items.
- harm(X): on the 62 both-pass items, mean change of log p of the answer's own tokens, X vs Z (T's change as reference).
- |dh|/|h| at the loop entry for P and F (answer positions).
- 95 % intervals by bootstrap over items (2 000 resamples), paired for differences.

## Decision rules
Test O (frozen, as in the research report; reported, it does not end the plan): strong G(P) >= 0.40,
partial 0.15-0.40, closed < 0.15 (also closed when the placebo or F reach half of G(P)).

**Stage 1 (the decision):**
- **Pass:** G(R-P with P) - G(R-Z) >= 0.15 with the lower end of its interval > 0; the placebo's gain over R-Z is less
  than half of R-P's gain over R-Z; and R-P with P does not move non-gap positions away from the teacher:
  non-gap KL(T || R-P with P) <= non-gap KL(T || Z).
- **Kill:** G(R-P with P) <= G(R-Z) + 0.05. Then even a perfect loop-entry writer with a trained reader adds nothing
  a LoRA alone cannot do on new tasks: stop the loop-entry table and report the mechanism.
- **Between:** report plainly; the author decides.
- Reported with the result: G(R-P with Z) (should stay near G(R-Z) or below: the knowledge has to come with the
  states), harm, flips, and both Test O numbers.

## Stop and limits
- The run stops early if Test O shows P-states are not on the model's path (sanity: G(T) = 1 by construction; G(L)
  and G(P) reported) only when a script error is found; no result-dependent stop inside the run.
- GPU estimate on the PC: Test O about 1 h, two readers about 1.2 h, reader evaluation about 0.7 h (forward-only
  speed unmeasured; stop and report if the measured speed makes the total exceed 6 h).
- The 164 held-out items are not used. Nothing here trains a table.
