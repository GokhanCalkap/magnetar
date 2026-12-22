# Mini v2 of the S table: a look-see before a full v2 (2026-12-03, evening; author's go-ahead)

Not a claim run. The S table hurt held-out pass@1 (-11.0 points, the result notes); check A found no implementation
bug; the silent export alone did not remove the harm on six lost held-out items (base 15/18, table 3/18, silent
5/18). The independent review point at the
training target: the table learned averaged pushes from off-policy DeepSeek text and was never told to leave the
model's own correct knowledge alone. This mini run tests the fix on a small scale.

**Recipe** (`scripts/table/v2_onpolicy.py`, `scripts/table/v2_mini.sh`):
- 144 S training tasks, stratified over the 12 areas (12 per area, seed 20261203); never held-out items.
- Texts: the base model's own answers without docs (one per task, serving sampling, min_p 0.05, reasoning budget
  2 560, at most 3 800 tokens so a text fits one training step), exactly the sampled token ids.
- teachercap on the base GGUF twice: with the task's docs in the prefix (teacher) and without (base).
- Target per position: the teacher's top-32 sharpened (log-probs / 0.5) only where the teacher's top-1 has p >= 0.6,
  differs from the base's top-1, and is a name piece (>= 3 letters/digits/underscore) occurring in the task's verified
  texts; everywhere else the base model's own top-32 (the table must change nothing).
- Start from the S table (`runs/s_train/table/ckpt_best`); every row the v2 texts never read is set to zero, row
  accumulators reset; `train_s.py --arm table --resume`, 2 epochs, validation every 25 steps, Amendment 2's early stop.
- Export with `--zero-untouched` (rows not updated by v2 are zero).

**Look-see and reading (written before the run):** the same six held-out items x 3 seeds as the silent look-see
(`scripts/s_peek.sh`). "Promising" if v2 passes >= 13/18 (base 15/18) and keeps or improves the one item the table
won (mcp-py structured-dataclass-list: base 0/3, table 1/3). "Not promising" if <= 8/18. In between: discuss.
Six items are far too few for a claim; a full v2 needs its own prereg and the dev (screen) gate before any held-out
run.
