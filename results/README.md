# Results

Copies of the saved result files, with their original names. [NUMBERS.md](../NUMBERS.md) links each printed number to a
file here.

| folder | contents |
|---|---|
| `scores/` | one line per answer: task id, condition, sample, pass or fail, tokens, kind of failure |
| `phase2_g0/`, `phase2_1c/` | the documentation gate and its task split |
| `phase2_screen/`, `phase2_p1/` | the screen and its task list |
| `phase2_api_pilot/`, `phase2_restyle/`, `phase2_p3a/` | API model comparison, rewriting pilot, data pipeline |
| `phase2_teacher/` | teacher run and the text fit check |
| `phase2_1d/` | checks of the training code and the llama.cpp patch |
| `phase2_s/` | training log, held-out evaluation, failure analysis, second recipe |
| `phase2_tl_stage0/`, `phase2_tl_stage1/` | key recurrence, reader oracle |
| `inject_retr_v0/` | retriever |

## What was changed or left out

- `scores/` was made for this repository from the full score files. Error messages were cut down to the kind of
  error, because they quote model answers. Answer texts are not published.
- Five screen tasks need a local security test application and are not released. They appear as
  `security/not-released-1` to `-5`, are missing from `phase2_p1/screen_manifest.json`, and still count in all totals.
- `phase2_screen/summary.json`: the breakdown by library was removed for the same reason; `weights_d44_start` was renamed
  `weights_start` and a remark was cut from `weight_rule`.
- `phase2_p3a/`: the tokenizer path was shortened to its file name; `d46_pct` was renamed `planned_pct`.
- `phase2_p3a/hand_check_train.jsonl`: findings of the reading of 30 training tasks. The tasks themselves are not published.
- `phase2_teacher/kaggle_run1b/results.json`: only the three results used here (`gpu_vs_cpu`, `speed`, `check_e`).
- `phase2_s/v2mini_*` were copied here from the run folder of the second recipe.

## Notes for reading

- In `scores/heldout_v2mini_peek.jsonl` some answers were scored twice; the first score of a key counts.
- Some check files carry the label "tiny, CPU" although they come from the real model. The script wrote a fixed label.
- `"pass": false` in the engine checks refers to a first bound that was too strict; see section 6 of the article.
- The names in `analysis_table_vs_base.json` under `top_names` are names that failing answers used.
