# Where every number comes from

Written by `python scripts/check_numbers.py --write`, which also rechecks each row. "Field" is the path inside the
JSON file; "recomputed" means the script computes the value again from per-answer scores or per-passage losses.
Rates and differences are stored as fractions and printed as percent or points.

## Gate and screen

| number | printed | file | field |
|---|---|---|---|
| gate: pass@1 without docs, % | 45.5 | `results/phase2_g0/summary.json` | `pooled > pass1_A` |
| gate: pass@1 with docs, % | 81.8 | `results/phase2_g0/summary.json` | `pooled > pass1_B` |
| gate: pass@1 with another task's docs, % | 41.4 | `results/phase2_g0/summary.json` | `pooled > pass1_C` |
| gate: docs - no docs, points | +36.4 | `results/phase2_g0/summary.json` | `pooled > B-A` |
| gate: interval, low | +26.3 | `results/phase2_g0/summary.json` | `pooled > B-A_ci95 > 0` |
| gate: interval, high | +46.5 | `results/phase2_g0/summary.json` | `pooled > B-A_ci95 > 1` |
| gate: right docs - wrong docs, points | +40.4 | `results/phase2_g0/summary.json` | `pooled > B-C` |
| gate: interval, low | +31.3 | `results/phase2_g0/summary.json` | `pooled > B-C_ci95 > 0` |
| gate: interval, high | +49.5 | `results/phase2_g0/summary.json` | `pooled > B-C_ci95 > 1` |
| gate: items | 99 | `results/phase2_g0/summary.json` | `n_items` |
| screen: items | 196 | `results/phase2_screen/summary.json` | `n_items` |
| screen: pass@1 without docs, % | 35.7 | `results/phase2_screen/summary.json` | `pooled > pass1_A` |
| screen: pass@1 with docs, % | 80.6 | `results/phase2_screen/summary.json` | `pooled > pass1_B` |
| screen: difference, points | +44.9 | `results/phase2_screen/summary.json` | `pooled > B-A` |
| screen: interval, low | +36.7 | `results/phase2_screen/summary.json` | `pooled > B-A_ci95 > 0` |
| screen: interval, high | +52.6 | `results/phase2_screen/summary.json` | `pooled > B-A_ci95 > 1` |
| screen: items that fail with docs | 38 | `results/phase2_screen/summary.json` | `pooled > B0_items` |
| published gate tasks | 70 | `tasks/` | `recomputed` |
| gate, no docs (from the scores), % | 45.5 | `results/scores/g0.jsonl` | `recomputed` |
| gate, docs (from the scores), % | 81.8 | `results/scores/g0.jsonl` | `recomputed` |
| screen, no docs (from the scores), % | 35.7 | `results/scores/screen.jsonl` | `recomputed` |
| screen, docs (from the scores), % | 80.6 | `results/scores/screen.jsonl` | `recomputed` |
| screen, retrieved docs (from the scores), % | 45.9 | `results/scores/screen_retriever.jsonl` | `recomputed` |

## Data

| number | printed | file | field |
|---|---|---|---|
| task-writing calls | 403 | `results/phase2_p3a/summary_s1.json` | `calls_ok` |
| tasks parsed | 1,966 | `results/phase2_p3a/summary_s1.json` | `tasks_parsed` |
| tasks kept | 1,185 | `results/phase2_p3a/summary_s1.json` | `tasks_kept` |
| drops: reference fails its own check | 647 | `results/phase2_p3a/summary_s1.json` | `verify_drops > ref_fails` |
| drops: outdated answer passes | 75 | `results/phase2_p3a/summary_s1.json` | `verify_drops > old_passes` |
| drops: empty answer passes | 4 | `results/phase2_p3a/summary_s1.json` | `verify_drops > empty_passes` |
| drops: overlap with evaluation sets | 74 | `results/phase2_p3a/summary_s1.json` | `verify_drops > eval_overlap` |
| answers written | 3,555 | `results/phase2_p3a/summary_s1.json` | `answers` |
| answers that pass | 3,420 | `results/phase2_p3a/summary_s1.json` | `answers_pass` |
| restyled texts with a valid form | 3,303 | `results/phase2_p3a/summary_s1.json` | `restyled_ok` |
| final texts of the main run | 3,156 | `results/phase2_p3a/summary_s1.json` | `final_texts` |
| tasks with a text, all runs | 1,220 | `results/phase2_p3a/summary_s_all.json` | `total > tasks_with_text` |
| texts, all runs | 3,336 | `results/phase2_p3a/summary_s_all.json` | `total > final_texts` |
| tokens, all runs | 1,195,609 | `results/phase2_p3a/summary_s_all.json` | `total > final_tokens` |
| API cost, all runs, USD | 6.60 | `results/phase2_p3a/summary_s1.json` | `projection > spent_all_s_runs_usd` |
| DeepSeek with docs, pass@1 on 191 items, % | 92.9 | `results/phase2_api_pilot/summary.json` | `pooled > pass1_api` |
| base with docs on the same items, % | 80.6 | `results/phase2_api_pilot/summary.json` | `pooled > pass1_local` |
| items of that comparison | 191 | `results/phase2_api_pilot/summary.json` | `n_items` |
| training tasks in the quality sample | 30 | `results/phase2_p3a/hand_check_train.jsonl` | `recomputed` |
| of these with a defect of the three kinds | 12 | `results/phase2_p3a/hand_check_train.jsonl` | `recomputed` |
| defects: share, % | 40 | `results/phase2_p3a/hand_check_train.jsonl` | `recomputed` |
| defects: interval, low (Wilson) | 25 | `results/phase2_p3a/hand_check_train.jsonl` | `recomputed` |
| defects: interval, high | 58 | `results/phase2_p3a/hand_check_train.jsonl` | `recomputed` |
| defects: test accepts a trivial answer | 5 | `results/phase2_p3a/hand_check_train.jsonl` | `recomputed` |
| defects: wrong version claim | 5 | `results/phase2_p3a/hand_check_train.jsonl` | `recomputed` |
| defects: reference lacks an import | 4 | `results/phase2_p3a/hand_check_train.jsonl` | `recomputed` |

## Teacher

| number | printed | file | field |
|---|---|---|---|
| teacher records | 1,198,945 | `results/phase2_teacher/full_run2.json` | `records` |
| check E: NLL of the model's own answers | 0.364 | `results/phase2_teacher/kaggle_run1b/results.json` | `check_e > value > token_weighted_nll > L` |
| check E: NLL of raw DeepSeek answers | 0.588 | `results/phase2_teacher/kaggle_run1b/results.json` | `check_e > value > token_weighted_nll > D` |
| check E: NLL of restyled answers | 0.657 | `results/phase2_teacher/kaggle_run1b/results.json` | `check_e > value > token_weighted_nll > R` |

## Main result

| number | printed | file | field |
|---|---|---|---|
| pass@1 base, % | 31.5 | `results/phase2_s/summary_base_table.json` | `arms > base > pass` |
| pass@1 table, % | 20.5 | `results/phase2_s/summary_base_table.json` | `arms > table > pass` |
| table - base, points | -11.0 | `results/phase2_s/summary_base_table.json` | `paired > diff` |
| interval, low | -15.7 | `results/phase2_s/summary_base_table.json` | `paired > ci95 > 0` |
| interval, high | -6.3 | `results/phase2_s/summary_base_table.json` | `paired > ci95 > 1` |
| items better with the table | 13 | `results/phase2_s/summary_base_table.json` | `paired > wins` |
| items worse with the table | 45 | `results/phase2_s/summary_base_table.json` | `paired > losses` |
| held-out items | 164 | `results/phase2_s/summary_base_table.json` | `paired > items` |
| answers per arm | 492 | `results/phase2_s/summary_base_table.json` | `arms > base > n` |
| docs in the prompt: pass@1, % | 89.6 | `results/phase2_s/summary_base_docs.json` | `arms > base_docs > pass` |
| docs - base, points | +58.1 | `results/phase2_s/summary_base_docs.json` | `paired > diff` |
| interval, low | +50.8 | `results/phase2_s/summary_base_docs.json` | `paired > ci95 > 0` |
| interval, high | +65.2 | `results/phase2_s/summary_base_docs.json` | `paired > ci95 > 1` |
| items better with docs | 114 | `results/phase2_s/summary_base_docs.json` | `paired > wins` |
| items worse with docs | 4 | `results/phase2_s/summary_base_docs.json` | `paired > losses` |
| correct answers, base | 155 | `results/scores/heldout_{base,table}.jsonl` | `recomputed` |
| correct answers, table | 101 | `results/scores/heldout_{base,table}.jsonl` | `recomputed` |
| correct answers, documentation | 147 | `results/scores/heldout_base_docs.jsonl` | `recomputed` |
| table - base (from the scores) | -11.0 | `results/scores/heldout_{base,table}.jsonl` | `recomputed` |
| interval, low (from the scores) | -15.7 | `results/scores/heldout_{base,table}.jsonl` | `recomputed` |
| interval, high (from the scores) | -6.3 | `results/scores/heldout_{base,table}.jsonl` | `recomputed` |
| published held-out tasks | 125 | `tasks/` | `recomputed` |
| public tasks: base, % | 37.9 | `results/scores/heldout_{base,table}.jsonl` | `recomputed` |
| public tasks: base + table, % | 22.9 | `results/scores/heldout_{base,table}.jsonl` | `recomputed` |
| public tasks: table - base | -14.9 | `results/scores/heldout_{base,table}.jsonl` | `recomputed` |
| public tasks: interval, low | -20.8 | `results/scores/heldout_{base,table}.jsonl` | `recomputed` |
| public tasks: interval, high | -9.6 | `results/scores/heldout_{base,table}.jsonl` | `recomputed` |
| docs - base (from the scores) | +58.1 | `results/scores/heldout_{base,base_docs}.jsonl` | `recomputed` |
| interval, low (from the scores) | +50.8 | `results/scores/heldout_{base,base_docs}.jsonl` | `recomputed` |
| interval, high (from the scores) | +65.2 | `results/scores/heldout_{base,base_docs}.jsonl` | `recomputed` |
| base, first sample only, % | 34.1 | `results/scores/heldout_{base,table}.jsonl` | `recomputed` |
| docs - base, one sample each | +55.5 | `results/scores/heldout_{base,base_docs}.jsonl` | `recomputed` |
| interval, low | +47.6 | `results/scores/heldout_{base,base_docs}.jsonl` | `recomputed` |
| interval, high | +63.4 | `results/scores/heldout_{base,base_docs}.jsonl` | `recomputed` |

## Per library

| number | printed | file | field |
|---|---|---|---|
| blender, base, % | 12.6 | `results/phase2_s/summary_base_table.json` | `arms > base > by_lib > A/blender` |
| blender, table, % | 16.1 | `results/phase2_s/summary_base_table.json` | `arms > table > by_lib > A/blender` |
| django, base, % | 28.3 | `results/phase2_s/summary_base_table.json` | `arms > base > by_lib > A/django` |
| django, table, % | 18.3 | `results/phase2_s/summary_base_table.json` | `arms > table > by_lib > A/django` |
| httpx, base, % | 56.7 | `results/phase2_s/summary_base_table.json` | `arms > base > by_lib > A/httpx` |
| httpx, table, % | 33.3 | `results/phase2_s/summary_base_table.json` | `arms > table > by_lib > A/httpx` |
| mcp-py, base, % | 0.0 | `results/phase2_s/summary_base_table.json` | `arms > base > by_lib > A/mcp-py` |
| mcp-py, table, % | 10.0 | `results/phase2_s/summary_base_table.json` | `arms > table > by_lib > A/mcp-py` |
| open3d, base, % | 0.0 | `results/phase2_s/summary_base_table.json` | `arms > base > by_lib > A/open3d` |
| open3d, table, % | 0.0 | `results/phase2_s/summary_base_table.json` | `arms > table > by_lib > A/open3d` |
| pe, base, % | 26.7 | `results/phase2_s/summary_base_table.json` | `arms > base > by_lib > A/pe` |
| pe, table, % | 6.7 | `results/phase2_s/summary_base_table.json` | `arms > table > by_lib > A/pe` |
| polars, base, % | 70.0 | `results/phase2_s/summary_base_table.json` | `arms > base > by_lib > A/polars` |
| polars, table, % | 20.0 | `results/phase2_s/summary_base_table.json` | `arms > table > by_lib > A/polars` |
| postgres, base, % | 36.7 | `results/phase2_s/summary_base_table.json` | `arms > base > by_lib > A/postgres` |
| postgres, table, % | 26.7 | `results/phase2_s/summary_base_table.json` | `arms > table > by_lib > A/postgres` |
| python, base, % | 62.7 | `results/phase2_s/summary_base_table.json` | `arms > base > by_lib > A/python` |
| python, table, % | 45.3 | `results/phase2_s/summary_base_table.json` | `arms > table > by_lib > A/python` |
| redis, base, % | 6.7 | `results/phase2_s/summary_base_table.json` | `arms > base > by_lib > A/redis` |
| redis, table, % | 3.3 | `results/phase2_s/summary_base_table.json` | `arms > table > by_lib > A/redis` |
| rust, base, % | 53.3 | `results/phase2_s/summary_base_table.json` | `arms > base > by_lib > A/rust` |
| rust, table, % | 26.7 | `results/phase2_s/summary_base_table.json` | `arms > table > by_lib > A/rust` |
| yara-x, base, % | 16.7 | `results/phase2_s/summary_base_table.json` | `arms > base > by_lib > A/yara-x` |
| yara-x, table, % | 13.3 | `results/phase2_s/summary_base_table.json` | `arms > table > by_lib > A/yara-x` |

## Training

| number | printed | file | field |
|---|---|---|---|
| validation KL before | 0.222 | `results/phase2_s/train_table_log.jsonl` | `0 > val_kl` |
| validation KL after | 0.119 | `results/phase2_s/train_table_best.json` | `val_kl` |
| steps | 840 | `results/phase2_s/train_table_best.json` | `step` |
| validation positions | 59,407 | `results/phase2_s/train_table_log.jsonl` | `0 > val_positions` |

## Engine checks

| number | printed | file | field |
|---|---|---|---|
| table: mean abs. log-prob difference | 0.051 | `results/phase2_s/check_export_table.json` | `target_lp_mean_abs_diff` |
| no table: mean abs. log-prob difference | 0.065 | `results/phase2_s/check_export_base.json` | `target_lp_mean_abs_diff` |
| table: top-1 agreement, % | 98.2 | `results/phase2_s/check_export_table.json` | `top1_agree` |
| no table: top-1 agreement, % | 98.0 | `results/phase2_s/check_export_base.json` | `top1_agree` |

## Failure analysis

| number | printed | file | field |
|---|---|---|---|
| missing-name failures, base | 133 | `results/phase2_s/analysis_table_vs_base.json` | `arms > base > invented_name_failures` |
| missing-name failures, table | 218 | `results/phase2_s/analysis_table_vs_base.json` | `arms > table > invented_name_failures` |
| name not in the training texts, base | 59 | `results/phase2_s/analysis_table_vs_base.json` | `arms > base > invented_name_not_in_training_texts` |
| name not in the training texts, table | 122 | `results/phase2_s/analysis_table_vs_base.json` | `arms > table > invented_name_not_in_training_texts` |
| reasoning-budget hits, base | 7 | `results/phase2_s/analysis_table_vs_base.json` | `arms > base > budget_hit` |
| reasoning-budget hits, table | 23 | `results/phase2_s/analysis_table_vs_base.json` | `arms > table > budget_hit` |
| items whose API names all occur in training | 140 | `results/phase2_s/analysis_table_vs_base.json` | `api_coverage > coverage=1 > items` |
| their pass@1, base, % | 34.0 | `results/phase2_s/analysis_table_vs_base.json` | `api_coverage > coverage=1 > base` |
| their pass@1, table, % | 20.2 | `results/phase2_s/analysis_table_vs_base.json` | `api_coverage > coverage=1 > table` |
| median answer length, lost items (45), base | 1,887 | `results/scores/heldout_{base,table}.jsonl` | `recomputed` |
| median answer length, lost items (45), table | 1,342 | `results/scores/heldout_{base,table}.jsonl` | `recomputed` |
| median answer length, tied items (106), base | 2,034 | `results/scores/heldout_{base,table}.jsonl` | `recomputed` |
| median answer length, tied items (106), table | 1,502 | `results/scores/heldout_{base,table}.jsonl` | `recomputed` |
| median answer length, won items (13), base | 1,689 | `results/scores/heldout_{base,table}.jsonl` | `recomputed` |
| median answer length, won items (13), table | 1,990 | `results/scores/heldout_{base,table}.jsonl` | `recomputed` |

## Second recipe

| number | printed | file | field |
|---|---|---|---|
| text positions | 171,738 | `results/phase2_s/v2mini_target_stats.json` | `positions` |
| teacher positions | 1,080 | `results/phase2_s/v2mini_target_stats.json` | `teacher_positions` |
| their share, % | 0.63 | `results/phase2_s/v2mini_target_stats.json` | `teacher_share` |
| six-item look: base, of 18 | 15 | `results/scores/` | `recomputed` |
| six-item look: table, of 18 | 3 | `results/scores/` | `recomputed` |
| six-item look: table with unused rows silenced, of 18 | 5 | `results/scores/` | `recomputed` |
| six-item look: second recipe, of 18 | 11 | `results/scores/` | `recomputed` |

## Key recurrence

| number | printed | file | field |
|---|---|---|---|
| best tag-free key family (mix): recurrence, % | 49.2 | `results/phase2_tl_stage0/recurrence.json` | `P1 > R-text(all) > families > K-mix > rec` |
| interval, low | 45.2 | `results/phase2_tl_stage0/recurrence.json` | `P1 > R-text(all) > ci95_by_task > K-mix > rec > 0` |
| interval, high | 53.2 | `results/phase2_tl_stage0/recurrence.json` | `P1 > R-text(all) > ci95_by_task > K-mix > rec > 1` |
| same: conflict, % | 90.7 | `results/phase2_tl_stage0/recurrence.json` | `P1 > R-text(all) > families > K-mix > conf_specific` |
| same: right token is the majority, % | 10.4 | `results/phase2_tl_stage0/recurrence.json` | `P1 > R-text(all) > families > K-mix > maj_specific` |
| strict reference, 2-gram, % | 12.7 | `results/phase2_tl_stage0/recurrence.json` | `P1 > R-gap > families > K0-2 > rec` |
| strict reference, 3-gram, % | 8.1 | `results/phase2_tl_stage0/recurrence.json` | `P1 > R-gap > families > K0-3 > rec` |
| strict reference, 4-gram, % | 5.5 | `results/phase2_tl_stage0/recurrence.json` | `P1 > R-gap > families > K0-4 > rec` |

## Reader oracle

| number | printed | file | field |
|---|---|---|---|
| evaluation items | 96 | `results/phase2_tl_stage1/summary.json` | `n_gap_items` |
| gap positions | 1,299 | `results/phase2_tl_stage1/summary.json` | `n_gap_positions` |
| G of the oracle states, no reader | 0.005 | `results/phase2_tl_stage1/summary.json` | `conds > P > G` |
| G of the wrong-docs states | 0.006 | `results/phase2_tl_stage1/summary.json` | `conds > PL > G` |
| G with the entry states of the no-docs run | 0.980 | `results/phase2_tl_stage1/summary.json` | `conds > L > G` |
| G of the reader with oracle states | 0.100 | `results/phase2_tl_stage1/summary.json` | `conds > RP_P > G` |
| G of the same reader with wrong-docs states | 0.097 | `results/phase2_tl_stage1/summary.json` | `conds > RP_PL > G` |
| G of the same reader with plain states | 0.096 | `results/phase2_tl_stage1/summary.json` | `conds > RP_Z > G` |
| G of the LoRA alone | 0.086 | `results/phase2_tl_stage1/summary.json` | `conds > RZ_Z > G` |
| difference | 0.015 | `results/phase2_tl_stage1/summary.json` | `stage1 > G_RP_P_minus_RZ` |
| interval, low | 0.006 | `results/phase2_tl_stage1/summary.json` | `stage1 > ci > 0` |
| interval, high | 0.023 | `results/phase2_tl_stage1/summary.json` | `stage1 > ci > 1` |

## Retriever

| number | printed | file | field |
|---|---|---|---|
| pass@1 with retrieved docs, % | 45.9 | `results/inject_retr_v0/summary.json` | `all > pass1_R` |
| gain over no docs, points | +10.2 | `results/inject_retr_v0/summary.json` | `all > R-A` |
| interval, low | +3.1 | `results/inject_retr_v0/summary.json` | `all > R-A_ci95 > 0` |
| interval, high | +17.3 | `results/inject_retr_v0/summary.json` | `all > R-A_ci95 > 1` |
| kept fraction | 0.23 | `results/inject_retr_v0/summary.json` | `all > kept_fraction` |
| covered items | 52 | `results/inject_retr_v0/summary.json` | `covered > n_items` |
| covered: no docs, % | 7.7 | `results/inject_retr_v0/summary.json` | `covered > pass1_A` |
| covered: retrieved, % | 53.8 | `results/inject_retr_v0/summary.json` | `covered > pass1_R` |
| covered: hand-picked docs, % | 82.7 | `results/inject_retr_v0/summary.json` | `covered > pass1_B` |
| covered: gain, points | +46.2 | `results/inject_retr_v0/summary.json` | `covered > R-A` |
| covered: interval, low | +32.7 | `results/inject_retr_v0/summary.json` | `covered > R-A_ci95 > 0` |
| covered: interval, high | +59.6 | `results/inject_retr_v0/summary.json` | `covered > R-A_ci95 > 1` |
| covered: kept fraction | 0.62 | `results/inject_retr_v0/summary.json` | `covered > kept_fraction` |
| covered: margin to half the gain, points | +8.7 | `results/inject_retr_v0/summary.json` | `covered > half_gain_margin` |
| covered: margin, low | -4.8 | `results/inject_retr_v0/summary.json` | `covered > half_gain_margin_ci95 > 0` |
| covered: margin, high | +21.2 | `results/inject_retr_v0/summary.json` | `covered > half_gain_margin_ci95 > 1` |
| uncovered: kept fraction | -0.08 | `results/inject_retr_v0/summary.json` | `uncovered > kept_fraction` |
| uncovered items | 144 | `results/inject_retr_v0/summary.json` | `uncovered > n_items` |
| uncovered: no docs, % | 45.8 | `results/inject_retr_v0/summary.json` | `uncovered > pass1_A` |
| uncovered: retrieved, % | 43.1 | `results/inject_retr_v0/summary.json` | `uncovered > pass1_R` |
| uncovered: hand-picked docs, % | 79.9 | `results/inject_retr_v0/summary.json` | `uncovered > pass1_B` |
| uncovered: gain, points | -2.8 | `results/inject_retr_v0/summary.json` | `uncovered > R-A` |
| uncovered: interval, low | -9.7 | `results/inject_retr_v0/summary.json` | `uncovered > R-A_ci95 > 0` |
| uncovered: interval, high | +4.2 | `results/inject_retr_v0/summary.json` | `uncovered > R-A_ci95 > 1` |

## LoopTable 1

| number | printed | file | field |
|---|---|---|---|
| base, single-hop, % | 0.2 | `looptable/results/final1/analysis.json` | `accuracy > A0\|T4\|hop1 > acc` |
| facts in the prompt, % | 100.0 | `looptable/results/final1/analysis.json` | `accuracy > A1\|T4\|hop1 > acc` |
| table, % | 13.2 | `looptable/results/final1/analysis.json` | `accuracy > A2\|T4\|hop1 > acc` |
| LoRA, % | 10.3 | `looptable/results/final1/analysis.json` | `accuracy > A3\|T4\|hop1 > acc` |
| table - base, points | +13.0 | `looptable/results/final1/analysis.json` | `hypotheses > H1 > diff_A2_minus_A0_T4_hop1 > 0` |
| interval, low | +11.9 | `looptable/results/final1/analysis.json` | `hypotheses > H1 > diff_A2_minus_A0_T4_hop1 > 1` |
| interval, high | +14.0 | `looptable/results/final1/analysis.json` | `hypotheses > H1 > diff_A2_minus_A0_T4_hop1 > 2` |
| WikiText perplexity, base | 14.1 | `looptable/results/final1/analysis.json` | `guard > A0 > wikitext_ppl` |
| WikiText perplexity, table | 261.7 | `looptable/results/final1/analysis.json` | `guard > A2 > wikitext_ppl` |
| WikiText perplexity, LoRA | 358.0 | `looptable/results/final1/analysis.json` | `guard > A3 > wikitext_ppl` |
| ARC-Easy, base, % | 78.4 | `looptable/results/final1/analysis.json` | `guard > A0 > arc_easy_acc_norm` |
| ARC-Easy, table, % | 34.6 | `looptable/results/final1/analysis.json` | `guard > A2 > arc_easy_acc_norm` |
| ARC-Easy, LoRA, % | 50.8 | `looptable/results/final1/analysis.json` | `guard > A3 > arc_easy_acc_norm` |
| masked table, % | 8.0 | `looptable/results/followup1/analysis.json` | `F1 > heldout > hop1 > T4 > 0` |
| masked table, WikiText perplexity | 19.5 | `looptable/results/followup1/analysis.json` | `F1 > variants > V1 > wikitext_ppl` |

## LoopTable 2

| number | printed | file | field |
|---|---|---|---|
| table: mean gain, % | +7.9 | `looptable/results/loopie/final/analysis.json` | `arms > table_2e18 > heldout_gain > mean > gain` |
| interval, low | +7.5 | `looptable/results/loopie/final/analysis.json` | `arms > table_2e18 > heldout_gain > mean > lo` |
| interval, high | +8.4 | `looptable/results/loopie/final/analysis.json` | `arms > table_2e18 > heldout_gain > mean > hi` |
| table 2^20: mean gain, % | +7.8 | `looptable/results/loopie/final/analysis.json` | `arms > table_2e20 > heldout_gain > mean > gain` |
| table 2^22: mean gain, % | +7.8 | `looptable/results/loopie/final/analysis.json` | `arms > table_2e22 > heldout_gain > mean > gain` |
| LoRA: mean gain, % | +11.4 | `looptable/results/loopie/final/analysis.json` | `arms > lora > heldout_gain > mean > gain` |
| interval, low | +10.8 | `looptable/results/loopie/final/analysis.json` | `arms > lora > heldout_gain > mean > lo` |
| interval, high | +12.0 | `looptable/results/loopie/final/analysis.json` | `arms > lora > heldout_gain > mean > hi` |
| large - small table, points | -0.11 | `looptable/results/loopie/final/analysis.json` | `hypotheses > H3 > diff` |
| interval, low | -0.21 | `looptable/results/loopie/final/analysis.json` | `hypotheses > H3 > lo` |
| interval, high | +0.00 | `looptable/results/loopie/final/analysis.json` | `hypotheses > H3 > hi` |
| WikiText perplexity ratio, table | 0.91 | `looptable/results/loopie/final/analysis.json` | `arms > table_2e18 > wikitext_ppl_ratio` |
| WikiText perplexity ratio, LoRA | 0.86 | `looptable/results/loopie/final/analysis.json` | `arms > lora > wikitext_ppl_ratio` |
| ARC-Easy, table, points | +1.2 | `looptable/results/loopie/final/analysis.json` | `arms > table_2e18 > arc_norm > diff` |
| ARC-Easy, LoRA, points | -1.2 | `looptable/results/loopie/final/analysis.json` | `arms > lora > arc_norm > diff` |
| MMLU, table, points | -0.4 | `looptable/results/loopie/final/analysis.json` | `arms > table_2e18 > mmlu > diff` |
| MMLU, LoRA, points | -2.6 | `looptable/results/loopie/final/analysis.json` | `arms > lora > mmlu > diff` |
| tokens/s, base | 19.8 | `looptable/results/loopie/final/analysis.json` | `hypotheses > H4 > base_tok_per_s` |
| tokens/s, table read from the SSD | 19.9 | `looptable/results/loopie/final/analysis.json` | `hypotheses > H4 > table_ssd_tok_per_s` |
| share of the gain with reset rows | 0.10 | `looptable/results/loopie/final/rows_check.json` | `variants > reset > share` |
| share of the gain with shuffled rows | 0.04 | `looptable/results/loopie/final/rows_check.json` | `variants > shuffled > share` |
| mean gain of table_2e18 (from the per-passage losses), % | +7.9 | `looptable/results/loopie/final/{base,table_2e18}/eval.json` | `recomputed` |
| mean gain of lora (from the per-passage losses), % | +11.4 | `looptable/results/loopie/final/{base,lora}/eval.json` | `recomputed` |

## Verdicts quoted in words

| statement | value | file | field |
|---|---|---|---|
| the restyled texts failed the fit check | False | `results/phase2_teacher/kaggle_run1b/results.json` | `check_e > value > fits` |
| the stop condition of the fit check was met | True | `results/phase2_teacher/kaggle_run1b/results.json` | `check_e > value > stop_R_ge_D` |
| reader oracle verdict | kill | `results/phase2_tl_stage1/summary.json` | `stage1 > verdict` |
| retriever verdict | fail | `results/inject_retr_v0/summary.json` | `verdict` |
| strict first-draft bound of the engine check, table | False | `results/phase2_s/check_export_table.json` | `pass` |
| strict first-draft bound of the engine check, no table | False | `results/phase2_s/check_export_base.json` | `pass` |
| LoopTable 1: H1 | fails | `looptable/results/final1/analysis.json` | `hypotheses > H1 > verdict` |
| LoopTable 1: mask check | False | `looptable/results/followup1/analysis.json` | `F1 > verdict > success` |
| LoopTable 2: H1 | True | `looptable/results/loopie/final/analysis.json` | `hypotheses > H1 > holds` |
| LoopTable 2: H2 | True | `looptable/results/loopie/final/analysis.json` | `hypotheses > H2 > holds` |
| LoopTable 2: H3 | False | `looptable/results/loopie/final/analysis.json` | `hypotheses > H3 > holds` |
| LoopTable 2: H4 | True | `looptable/results/loopie/final/analysis.json` | `hypotheses > H4 > holds` |
| LoopTable 2: size-and-SSD claim | False | `looptable/results/loopie/final/analysis.json` | `hypotheses > ssd_claim` |

## Settings

Numbers of the setup, fixed before the runs. The script checks that the file contains them.

| setting | file |
|---|---|
| rows per hash head: 2^20 | `prereg/phase2_s_train.md` |
| 12 columns, 2-, 3-, 4-grams, 4 heads, 64 values per row | `prereg/phase2_s_train.md` |
| 90 further held-out tasks, 10 per library | `prereg/phase2_s_train.md` |
| read after layer 5 | `prereg/phase2_s_train.md` |
| looped layers 6-17 | `prereg/phase2_tl_stage0.md` |
| top-32 teacher targets | `prereg/phase2_teacher.md` |
| gate bias -4 | `prereg/phase2_s_train.md` |
| 3 samples, seeds 9000 to 9002 | `prereg/phase2_s_train.md` |
| reasoning budget 12,288, min_p 0.05 | `prereg/phase2_g0.md` |
| bootstrap: 10,000 resamples, seed 20261203 | `prereg/phase2_s_train.md` |
| 2 epochs at most | `prereg/phase2_s_train.md` |
| gate rule: at least 5 points | `prereg/phase2_g0.md` |
| second recipe: 144 tasks | `prereg/phase2_s_v2_mini.md` |
| teacher top-1 probability at least 0.6 | `prereg/phase2_s_v2_mini.md` |
| promising from 13 of 18, not promising up to 8 of 18 | `prereg/phase2_s_v2_mini.md` |
| recurrence bar 30 %, conflict bar 50 % | `prereg/phase2_tl_stage0.md` |
| conflict bar 50 % | `prereg/phase2_tl_stage0.md` |
| oracle: go on from 0.15 | `prereg/phase2_tl_stage1.md` |
| oracle: stop within 0.05 | `prereg/phase2_tl_stage1.md` |
| retriever: 4 chunks, 4,500 characters | `prereg/inject_retriever_v0.md` |
| retriever: 12 of 45 libraries covered | `prereg/inject_retriever_v0.md` |
| retriever bar 0.5 | `prereg/inject_retriever_v0.md` |
| 608 documentation sections | `prereg/inject_retriever_v0.md` |
| 2,009 answers scored again | `prereg/phase2_s_run.md` |
| general-coding guard, 40 tasks | `prereg/phase2_s_train.md` |
| LoopTable 1: bar of 20 points | `looptable/prereg/first.yaml` |
| LoopTable 1: 800 people | `looptable/prereg/first.yaml` |
| LoopTable 2: 10,485,760 training tokens | `looptable/prereg/loopie.yaml` |
| LoopTable 2: 1,000 passages | `looptable/prereg/loopie.yaml` |
| LoopTable 2: at least 3 % | `looptable/prereg/loopie.yaml` |
