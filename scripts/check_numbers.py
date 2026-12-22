"""Recheck every number of ARTICLE.md and README.md against the saved result files. CPU only, needs numpy.

  python scripts/check_numbers.py            check; exit code 1 if anything disagrees
  python scripts/check_numbers.py --write    check, then rewrite NUMBERS.md

Three kinds of rows:
  VALUES     a printed value, the JSON file and the field it comes from (" > " separates the keys)
  recomputed values computed again here from the per-answer scores in results/scores/ (and LoopTable's per-passage
             losses), including the bootstrap intervals, and compared with the summary files where those exist
  SETTINGS   numbers of the setup; the check is that the quoted text occurs in the named file
Every printed value must also occur in ARTICLE.md, README.md or looptable/README.md.
"""
import collections
import json
import os
import statistics
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S, SC, T, D, R, G0 = "results/phase2_s/", "results/phase2_screen/summary.json", "results/phase2_teacher/", \
    "results/phase2_p3a/", "results/inject_retr_v0/summary.json", "results/phase2_g0/summary.json"
S0, S1 = "results/phase2_tl_stage0/recurrence.json", "results/phase2_tl_stage1/summary.json"
L1, L1F, L2 = "looptable/results/final1/analysis.json", "looptable/results/followup1/analysis.json", \
    "looptable/results/loopie/final/analysis.json"
PCT, PP, INT, SEP = (100, "{:.1f}"), (100, "{:+.1f}"), (1, "{:.0f}"), (1, "{:,.0f}")


def f(n, sign=False, scale=1):
    return scale, "{:" + ("+" if sign else "") + f".{n}f" + "}"


VALUES = [
    # (section, what, printed, file, field, (scale, format))
    ("Gate and screen", "gate: pass@1 without docs, %", "45.5", G0, "pooled > pass1_A", PCT),
    ("Gate and screen", "gate: pass@1 with docs, %", "81.8", G0, "pooled > pass1_B", PCT),
    ("Gate and screen", "gate: pass@1 with another task's docs, %", "41.4", G0, "pooled > pass1_C", PCT),
    ("Gate and screen", "gate: docs - no docs, points", "+36.4", G0, "pooled > B-A", PP),
    ("Gate and screen", "gate: interval, low", "+26.3", G0, "pooled > B-A_ci95 > 0", PP),
    ("Gate and screen", "gate: interval, high", "+46.5", G0, "pooled > B-A_ci95 > 1", PP),
    ("Gate and screen", "gate: right docs - wrong docs, points", "+40.4", G0, "pooled > B-C", PP),
    ("Gate and screen", "gate: interval, low", "+31.3", G0, "pooled > B-C_ci95 > 0", PP),
    ("Gate and screen", "gate: interval, high", "+49.5", G0, "pooled > B-C_ci95 > 1", PP),
    ("Gate and screen", "gate: items", "99", G0, "n_items", INT),
    ("Gate and screen", "screen: items", "196", SC, "n_items", INT),
    ("Gate and screen", "screen: pass@1 without docs, %", "35.7", SC, "pooled > pass1_A", PCT),
    ("Gate and screen", "screen: pass@1 with docs, %", "80.6", SC, "pooled > pass1_B", PCT),
    ("Gate and screen", "screen: difference, points", "+44.9", SC, "pooled > B-A", PP),
    ("Gate and screen", "screen: interval, low", "+36.7", SC, "pooled > B-A_ci95 > 0", PP),
    ("Gate and screen", "screen: interval, high", "+52.6", SC, "pooled > B-A_ci95 > 1", PP),
    ("Gate and screen", "screen: items that fail with docs", "38", SC, "pooled > B0_items", INT),
    ("Data", "task-writing calls", "403", D + "summary_s1.json", "calls_ok", INT),
    ("Data", "tasks parsed", "1,966", D + "summary_s1.json", "tasks_parsed", SEP),
    ("Data", "tasks kept", "1,185", D + "summary_s1.json", "tasks_kept", SEP),
    ("Data", "drops: reference fails its own check", "647", D + "summary_s1.json", "verify_drops > ref_fails", INT),
    ("Data", "drops: outdated answer passes", "75", D + "summary_s1.json", "verify_drops > old_passes", INT),
    ("Data", "drops: empty answer passes", "4", D + "summary_s1.json", "verify_drops > empty_passes", INT),
    ("Data", "drops: overlap with evaluation sets", "74", D + "summary_s1.json", "verify_drops > eval_overlap", INT),
    ("Data", "answers written", "3,555", D + "summary_s1.json", "answers", SEP),
    ("Data", "answers that pass", "3,420", D + "summary_s1.json", "answers_pass", SEP),
    ("Data", "restyled texts with a valid form", "3,303", D + "summary_s1.json", "restyled_ok", SEP),
    ("Data", "final texts of the main run", "3,156", D + "summary_s1.json", "final_texts", SEP),
    ("Data", "tasks with a text, all runs", "1,220", D + "summary_s_all.json", "total > tasks_with_text", SEP),
    ("Data", "texts, all runs", "3,336", D + "summary_s_all.json", "total > final_texts", SEP),
    ("Data", "tokens, all runs", "1,195,609", D + "summary_s_all.json", "total > final_tokens", SEP),
    ("Data", "API cost, all runs, USD", "6.60", D + "summary_s1.json", "projection > spent_all_s_runs_usd", f(2)),
    ("Data", "DeepSeek with docs, pass@1 on 191 items, %", "92.9", "results/phase2_api_pilot/summary.json", "pooled > pass1_api", PCT),
    ("Data", "base with docs on the same items, %", "80.6", "results/phase2_api_pilot/summary.json", "pooled > pass1_local", PCT),
    ("Data", "items of that comparison", "191", "results/phase2_api_pilot/summary.json", "n_items", INT),
    ("Teacher", "teacher records", "1,198,945", T + "full_run2.json", "records", SEP),
    ("Teacher", "check E: NLL of the model's own answers", "0.364", T + "kaggle_run1b/results.json", "check_e > value > token_weighted_nll > L", f(3)),
    ("Teacher", "check E: NLL of raw DeepSeek answers", "0.588", T + "kaggle_run1b/results.json", "check_e > value > token_weighted_nll > D", f(3)),
    ("Teacher", "check E: NLL of restyled answers", "0.657", T + "kaggle_run1b/results.json", "check_e > value > token_weighted_nll > R", f(3)),
    ("Main result", "pass@1 base, %", "31.5", S + "summary_base_table.json", "arms > base > pass", PCT),
    ("Main result", "pass@1 table, %", "20.5", S + "summary_base_table.json", "arms > table > pass", PCT),
    ("Main result", "table - base, points", "-11.0", S + "summary_base_table.json", "paired > diff", PP),
    ("Main result", "interval, low", "-15.7", S + "summary_base_table.json", "paired > ci95 > 0", PP),
    ("Main result", "interval, high", "-6.3", S + "summary_base_table.json", "paired > ci95 > 1", PP),
    ("Main result", "items better with the table", "13", S + "summary_base_table.json", "paired > wins", INT),
    ("Main result", "items worse with the table", "45", S + "summary_base_table.json", "paired > losses", INT),
    ("Main result", "held-out items", "164", S + "summary_base_table.json", "paired > items", INT),
    ("Main result", "answers per arm", "492", S + "summary_base_table.json", "arms > base > n", INT),
    ("Main result", "docs in the prompt: pass@1, %", "89.6", S + "summary_base_docs.json", "arms > base_docs > pass", PCT),
    ("Main result", "docs - base, points", "+58.1", S + "summary_base_docs.json", "paired > diff", PP),
    ("Main result", "interval, low", "+50.8", S + "summary_base_docs.json", "paired > ci95 > 0", PP),
    ("Main result", "interval, high", "+65.2", S + "summary_base_docs.json", "paired > ci95 > 1", PP),
    ("Main result", "items better with docs", "114", S + "summary_base_docs.json", "paired > wins", INT),
    ("Main result", "items worse with docs", "4", S + "summary_base_docs.json", "paired > losses", INT),
    *[("Per library", f"{lib}, {arm}, %", v, S + "summary_base_table.json", f"arms > {arm} > by_lib > A/{lib}", PCT)
      for lib, b, t in (("blender", "12.6", "16.1"), ("django", "28.3", "18.3"), ("httpx", "56.7", "33.3"),
                        ("mcp-py", "0.0", "10.0"), ("open3d", "0.0", "0.0"), ("pe", "26.7", "6.7"),
                        ("polars", "70.0", "20.0"), ("postgres", "36.7", "26.7"), ("python", "62.7", "45.3"),
                        ("redis", "6.7", "3.3"), ("rust", "53.3", "26.7"), ("yara-x", "16.7", "13.3"))
      for arm, v in (("base", b), ("table", t))],
    ("Training", "validation KL before", "0.222", S + "train_table_log.jsonl", "0 > val_kl", f(3)),
    ("Training", "validation KL after", "0.119", S + "train_table_best.json", "val_kl", f(3)),
    ("Training", "steps", "840", S + "train_table_best.json", "step", INT),
    ("Training", "validation positions", "59,407", S + "train_table_log.jsonl", "0 > val_positions", SEP),
    ("Engine checks", "table: mean abs. log-prob difference", "0.051", S + "check_export_table.json", "target_lp_mean_abs_diff", f(3)),
    ("Engine checks", "no table: mean abs. log-prob difference", "0.065", S + "check_export_base.json", "target_lp_mean_abs_diff", f(3)),
    ("Engine checks", "table: top-1 agreement, %", "98.2", S + "check_export_table.json", "top1_agree", PCT),
    ("Engine checks", "no table: top-1 agreement, %", "98.0", S + "check_export_base.json", "top1_agree", PCT),
    ("Failure analysis", "missing-name failures, base", "133", S + "analysis_table_vs_base.json", "arms > base > invented_name_failures", INT),
    ("Failure analysis", "missing-name failures, table", "218", S + "analysis_table_vs_base.json", "arms > table > invented_name_failures", INT),
    ("Failure analysis", "name not in the training texts, base", "59", S + "analysis_table_vs_base.json", "arms > base > invented_name_not_in_training_texts", INT),
    ("Failure analysis", "name not in the training texts, table", "122", S + "analysis_table_vs_base.json", "arms > table > invented_name_not_in_training_texts", INT),
    ("Failure analysis", "reasoning-budget hits, base", "7", S + "analysis_table_vs_base.json", "arms > base > budget_hit", INT),
    ("Failure analysis", "reasoning-budget hits, table", "23", S + "analysis_table_vs_base.json", "arms > table > budget_hit", INT),
    ("Failure analysis", "items whose API names all occur in training", "140", S + "analysis_table_vs_base.json", "api_coverage > coverage=1 > items", INT),
    ("Failure analysis", "their pass@1, base, %", "34.0", S + "analysis_table_vs_base.json", "api_coverage > coverage=1 > base", PCT),
    ("Failure analysis", "their pass@1, table, %", "20.2", S + "analysis_table_vs_base.json", "api_coverage > coverage=1 > table", PCT),
    ("Second recipe", "text positions", "171,738", S + "v2mini_target_stats.json", "positions", SEP),
    ("Second recipe", "teacher positions", "1,080", S + "v2mini_target_stats.json", "teacher_positions", SEP),
    ("Second recipe", "their share, %", "0.63", S + "v2mini_target_stats.json", "teacher_share", f(2, scale=100)),
    ("Key recurrence", "best tag-free key family (mix): recurrence, %", "49.2", S0, "P1 > R-text(all) > families > K-mix > rec", PCT),
    ("Key recurrence", "interval, low", "45.2", S0, "P1 > R-text(all) > ci95_by_task > K-mix > rec > 0", PCT),
    ("Key recurrence", "interval, high", "53.2", S0, "P1 > R-text(all) > ci95_by_task > K-mix > rec > 1", PCT),
    ("Key recurrence", "same: conflict, %", "90.7", S0, "P1 > R-text(all) > families > K-mix > conf_specific", PCT),
    ("Key recurrence", "same: right token is the majority, %", "10.4", S0, "P1 > R-text(all) > families > K-mix > maj_specific", PCT),
    ("Key recurrence", "strict reference, 2-gram, %", "12.7", S0, "P1 > R-gap > families > K0-2 > rec", PCT),
    ("Key recurrence", "strict reference, 3-gram, %", "8.1", S0, "P1 > R-gap > families > K0-3 > rec", PCT),
    ("Key recurrence", "strict reference, 4-gram, %", "5.5", S0, "P1 > R-gap > families > K0-4 > rec", PCT),
    ("Reader oracle", "evaluation items", "96", S1, "n_gap_items", INT),
    ("Reader oracle", "gap positions", "1,299", S1, "n_gap_positions", SEP),
    ("Reader oracle", "G of the oracle states, no reader", "0.005", S1, "conds > P > G", f(3)),
    ("Reader oracle", "G of the wrong-docs states", "0.006", S1, "conds > PL > G", f(3)),
    ("Reader oracle", "G with the entry states of the no-docs run", "0.980", S1, "conds > L > G", f(3)),
    ("Reader oracle", "G of the reader with oracle states", "0.100", S1, "conds > RP_P > G", f(3)),
    ("Reader oracle", "G of the same reader with wrong-docs states", "0.097", S1, "conds > RP_PL > G", f(3)),
    ("Reader oracle", "G of the same reader with plain states", "0.096", S1, "conds > RP_Z > G", f(3)),
    ("Reader oracle", "G of the LoRA alone", "0.086", S1, "conds > RZ_Z > G", f(3)),
    ("Reader oracle", "difference", "0.015", S1, "stage1 > G_RP_P_minus_RZ", f(3)),
    ("Reader oracle", "interval, low", "0.006", S1, "stage1 > ci > 0", f(3)),
    ("Reader oracle", "interval, high", "0.023", S1, "stage1 > ci > 1", f(3)),
    ("Retriever", "pass@1 with retrieved docs, %", "45.9", R, "all > pass1_R", PCT),
    ("Retriever", "gain over no docs, points", "+10.2", R, "all > R-A", PP),
    ("Retriever", "interval, low", "+3.1", R, "all > R-A_ci95 > 0", PP),
    ("Retriever", "interval, high", "+17.3", R, "all > R-A_ci95 > 1", PP),
    ("Retriever", "kept fraction", "0.23", R, "all > kept_fraction", f(2)),
    ("Retriever", "covered items", "52", R, "covered > n_items", INT),
    ("Retriever", "covered: no docs, %", "7.7", R, "covered > pass1_A", PCT),
    ("Retriever", "covered: retrieved, %", "53.8", R, "covered > pass1_R", PCT),
    ("Retriever", "covered: hand-picked docs, %", "82.7", R, "covered > pass1_B", PCT),
    ("Retriever", "covered: gain, points", "+46.2", R, "covered > R-A", PP),
    ("Retriever", "covered: interval, low", "+32.7", R, "covered > R-A_ci95 > 0", PP),
    ("Retriever", "covered: interval, high", "+59.6", R, "covered > R-A_ci95 > 1", PP),
    ("Retriever", "covered: kept fraction", "0.62", R, "covered > kept_fraction", f(2)),
    ("Retriever", "covered: margin to half the gain, points", "+8.7", R, "covered > half_gain_margin", PP),
    ("Retriever", "covered: margin, low", "-4.8", R, "covered > half_gain_margin_ci95 > 0", PP),
    ("Retriever", "covered: margin, high", "+21.2", R, "covered > half_gain_margin_ci95 > 1", PP),
    ("Retriever", "uncovered: kept fraction", "-0.08", R, "uncovered > kept_fraction", f(2)),
    ("Retriever", "uncovered items", "144", R, "uncovered > n_items", INT),
    ("Retriever", "uncovered: no docs, %", "45.8", R, "uncovered > pass1_A", PCT),
    ("Retriever", "uncovered: retrieved, %", "43.1", R, "uncovered > pass1_R", PCT),
    ("Retriever", "uncovered: hand-picked docs, %", "79.9", R, "uncovered > pass1_B", PCT),
    ("Retriever", "uncovered: gain, points", "-2.8", R, "uncovered > R-A", PP),
    ("Retriever", "uncovered: interval, low", "-9.7", R, "uncovered > R-A_ci95 > 0", PP),
    ("Retriever", "uncovered: interval, high", "+4.2", R, "uncovered > R-A_ci95 > 1", PP),
    ("LoopTable 1", "base, single-hop, %", "0.2", L1, "accuracy > A0|T4|hop1 > acc", f(1)),
    ("LoopTable 1", "facts in the prompt, %", "100.0", L1, "accuracy > A1|T4|hop1 > acc", f(1)),
    ("LoopTable 1", "table, %", "13.2", L1, "accuracy > A2|T4|hop1 > acc", f(1)),
    ("LoopTable 1", "LoRA, %", "10.3", L1, "accuracy > A3|T4|hop1 > acc", f(1)),
    ("LoopTable 1", "table - base, points", "+13.0", L1, "hypotheses > H1 > diff_A2_minus_A0_T4_hop1 > 0", f(1, True)),
    ("LoopTable 1", "interval, low", "+11.9", L1, "hypotheses > H1 > diff_A2_minus_A0_T4_hop1 > 1", f(1, True)),
    ("LoopTable 1", "interval, high", "+14.0", L1, "hypotheses > H1 > diff_A2_minus_A0_T4_hop1 > 2", f(1, True)),
    ("LoopTable 1", "WikiText perplexity, base", "14.1", L1, "guard > A0 > wikitext_ppl", f(1)),
    ("LoopTable 1", "WikiText perplexity, table", "261.7", L1, "guard > A2 > wikitext_ppl", f(1)),
    ("LoopTable 1", "WikiText perplexity, LoRA", "358.0", L1, "guard > A3 > wikitext_ppl", f(1)),
    ("LoopTable 1", "ARC-Easy, base, %", "78.4", L1, "guard > A0 > arc_easy_acc_norm", PCT),
    ("LoopTable 1", "ARC-Easy, table, %", "34.6", L1, "guard > A2 > arc_easy_acc_norm", PCT),
    ("LoopTable 1", "ARC-Easy, LoRA, %", "50.8", L1, "guard > A3 > arc_easy_acc_norm", PCT),
    ("LoopTable 1", "masked table, %", "8.0", L1F, "F1 > heldout > hop1 > T4 > 0", f(1)),
    ("LoopTable 1", "masked table, WikiText perplexity", "19.5", L1F, "F1 > variants > V1 > wikitext_ppl", f(1)),
    ("LoopTable 2", "table: mean gain, %", "+7.9", L2, "arms > table_2e18 > heldout_gain > mean > gain", PP),
    ("LoopTable 2", "interval, low", "+7.5", L2, "arms > table_2e18 > heldout_gain > mean > lo", PP),
    ("LoopTable 2", "interval, high", "+8.4", L2, "arms > table_2e18 > heldout_gain > mean > hi", PP),
    ("LoopTable 2", "table 2^20: mean gain, %", "+7.8", L2, "arms > table_2e20 > heldout_gain > mean > gain", PP),
    ("LoopTable 2", "table 2^22: mean gain, %", "+7.8", L2, "arms > table_2e22 > heldout_gain > mean > gain", PP),
    ("LoopTable 2", "LoRA: mean gain, %", "+11.4", L2, "arms > lora > heldout_gain > mean > gain", PP),
    ("LoopTable 2", "interval, low", "+10.8", L2, "arms > lora > heldout_gain > mean > lo", PP),
    ("LoopTable 2", "interval, high", "+12.0", L2, "arms > lora > heldout_gain > mean > hi", PP),
    ("LoopTable 2", "large - small table, points", "-0.11", L2, "hypotheses > H3 > diff", f(2, True, 100)),
    ("LoopTable 2", "interval, low", "-0.21", L2, "hypotheses > H3 > lo", f(2, True, 100)),
    ("LoopTable 2", "interval, high", "+0.00", L2, "hypotheses > H3 > hi", f(2, True, 100)),
    ("LoopTable 2", "WikiText perplexity ratio, table", "0.91", L2, "arms > table_2e18 > wikitext_ppl_ratio", f(2)),
    ("LoopTable 2", "WikiText perplexity ratio, LoRA", "0.86", L2, "arms > lora > wikitext_ppl_ratio", f(2)),
    ("LoopTable 2", "ARC-Easy, table, points", "+1.2", L2, "arms > table_2e18 > arc_norm > diff", PP),
    ("LoopTable 2", "ARC-Easy, LoRA, points", "-1.2", L2, "arms > lora > arc_norm > diff", PP),
    ("LoopTable 2", "MMLU, table, points", "-0.4", L2, "arms > table_2e18 > mmlu > diff", PP),
    ("LoopTable 2", "MMLU, LoRA, points", "-2.6", L2, "arms > lora > mmlu > diff", PP),
    ("LoopTable 2", "tokens/s, base", "19.8", L2, "hypotheses > H4 > base_tok_per_s", f(1)),
    ("LoopTable 2", "tokens/s, table read from the SSD", "19.9", L2, "hypotheses > H4 > table_ssd_tok_per_s", f(1)),
    ("LoopTable 2", "share of the gain with reset rows", "0.10", "looptable/results/loopie/final/rows_check.json", "variants > reset > share", f(2)),
    ("LoopTable 2", "share of the gain with shuffled rows", "0.04", "looptable/results/loopie/final/rows_check.json", "variants > shuffled > share", f(2)),
]

FLAGS = [
    # verdicts and flags quoted in words
    ("the restyled texts failed the fit check", T + "kaggle_run1b/results.json", "check_e > value > fits", False),
    ("the stop condition of the fit check was met", T + "kaggle_run1b/results.json", "check_e > value > stop_R_ge_D", True),
    ("reader oracle verdict", S1, "stage1 > verdict", "kill"),
    ("retriever verdict", R, "verdict", "fail"),
    ("strict first-draft bound of the engine check, table", S + "check_export_table.json", "pass", False),
    ("strict first-draft bound of the engine check, no table", S + "check_export_base.json", "pass", False),
    ("LoopTable 1: H1", L1, "hypotheses > H1 > verdict", "fails"),
    ("LoopTable 1: mask check", L1F, "F1 > verdict > success", False),
    ("LoopTable 2: H1", L2, "hypotheses > H1 > holds", True),
    ("LoopTable 2: H2", L2, "hypotheses > H2 > holds", True),
    ("LoopTable 2: H3", L2, "hypotheses > H3 > holds", False),
    ("LoopTable 2: H4", L2, "hypotheses > H4 > holds", True),
    ("LoopTable 2: size-and-SSD claim", L2, "hypotheses > ssd_claim", False),
]

P = "prereg/"
SETTINGS = [
    ("rows per hash head: 2^20", P + "phase2_s_train.md", "2^20 rows per head"),
    ("12 columns, 2-, 3-, 4-grams, 4 heads, 64 values per row", P + "phase2_s_train.md", "12 columns (2-, 3-, 4-grams x 4 hash heads), 2^20 rows per head, 64 dims"),
    ("90 further held-out tasks, 10 per library", P + "phase2_s_train.md", "the 90 held-out items of the new areas (10 each"),
    ("read after layer 5", P + "phase2_s_train.md", "attached at the output of\n  layer 5"),
    ("looped layers 6-17", P + "phase2_tl_stage0.md", "layers 6-17"),
    ("top-32 teacher targets", P + "phase2_teacher.md", "top-32 tokens with\nlog-probabilities"),
    ("gate bias -4", P + "phase2_s_train.md", "bias starts at -4"),
    ("3 samples, seeds 9000 to 9002", P + "phase2_s_train.md", "seeds 9000, 9001, 9002"),
    ("reasoning budget 12,288, min_p 0.05", P + "phase2_g0.md", "reasoning budget 12 288 tokens"),
    ("bootstrap: 10,000 resamples, seed 20261203", P + "phase2_s_train.md", "10 000 resamples, seed\n20261203"),
    ("2 epochs at most", P + "phase2_s_train.md", "at most 2 epochs"),
    ("gate rule: at least 5 points", P + "phase2_g0.md", "B - A >= 5 points"),
    ("second recipe: 144 tasks", P + "phase2_s_v2_mini.md", "144 S training tasks"),
    ("teacher top-1 probability at least 0.6", P + "phase2_s_v2_mini.md", "p >= 0.6"),
    ("promising from 13 of 18, not promising up to 8 of 18", P + "phase2_s_v2_mini.md", ">= 13/18"),
    ("recurrence bar 30 %, conflict bar 50 %", P + "phase2_tl_stage0.md", "rec >= 30 %"),
    ("conflict bar 50 %", P + "phase2_tl_stage0.md", "conf < 50 %"),
    ("oracle: go on from 0.15", P + "phase2_tl_stage1.md", ">= 0.15"),
    ("oracle: stop within 0.05", P + "phase2_tl_stage1.md", "+ 0.05"),
    ("retriever: 4 chunks, 4,500 characters", P + "inject_retriever_v0.md", "up to 4 chunks within 4 500 characters"),
    ("retriever: 12 of 45 libraries covered", P + "inject_retriever_v0.md", "only for 12 of the screen's 45 libraries"),
    ("retriever bar 0.5", P + "inject_retriever_v0.md", ">= 0.5"),
    ("608 documentation sections", P + "inject_retriever_v0.md", "608 upstream docs sections"),
    ("2,009 answers scored again", P + "phase2_s_run.md", "2 009 of 3 555"),
    ("general-coding guard, 40 tasks", P + "phase2_s_train.md", "40 tasks"),
    ("LoopTable 1: bar of 20 points", "looptable/prereg/first.yaml", "min_diff: 0.20"),
    ("LoopTable 1: 800 people", "looptable/prereg/first.yaml", "n_heldout_people: 800"),
    ("LoopTable 2: 10,485,760 training tokens", "looptable/prereg/loopie.yaml", "tokens: 10485760"),
    ("LoopTable 2: 1,000 passages", "looptable/prereg/loopie.yaml", "all 1,000 held-out passages"),
    ("LoopTable 2: at least 3 %", "looptable/prereg/loopie.yaml", "held-out mean gain >= 3 %"),
]


def read(path):
    with open(os.path.join(ROOT, path), encoding="utf-8") as fh:
        return fh.read()


_cache = {}


def field(path, pointer):
    if path not in _cache:
        t = read(path)
        _cache[path] = [json.loads(x) for x in t.splitlines() if x.strip()] if path.endswith(".jsonl") else json.loads(t)
    v = _cache[path]
    for k in pointer.split(" > "):
        v = v[int(k)] if isinstance(v, list) else v[k]
    return v


def show(v, fmt):
    s = fmt[1].format(v * fmt[0])
    return s


def scores(name):
    out = {}
    for line in read(f"results/scores/{name}.jsonl").splitlines():
        r = json.loads(line)
        out.setdefault((r["id"], r["cond"], r["sample"]), r)      # the first score of a key counts
    return out


def item_means(sc, cond, samples=(0, 1, 2)):
    d = collections.defaultdict(list)
    for (i, c, s), r in sc.items():
        if c == cond and s in samples:
            d[i].append(r["pass"])
    return {i: float(np.mean(v)) for i, v in d.items()}


def paired(x, y, seed=20261203, n=10000):
    """y - x per item, with the bootstrap of scripts/kgap/s_eval.py."""
    items = sorted(set(x) & set(y))
    d = np.array([y[i] - x[i] for i in items])
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), size=(n, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)), int((d > 0).sum()), int((d < 0).sum())


def task_ids(split):
    """ids of the published tasks"""
    return {json.loads(line)["id"] for line in read(f"tasks/{split}.jsonl").splitlines() if line.strip()}


def wilson(k, n, z=1.959964):
    m, h = (k + z * z / 2) / (n + z * z), z * (k * (n - k) / n + z * z / 4) ** 0.5 / (n + z * z)
    return m - h, m + h


def recomputed():
    """rows (section, what, printed, value, source, reference value or None)"""
    rows = []
    base, table, docs = scores("heldout_base"), scores("heldout_table"), scores("heldout_base_docs")
    b, t, d = item_means(base, "A"), item_means(table, "A"), item_means(docs, "B")
    src = "results/scores/heldout_{base,table}.jsonl"
    rows.append(("Main result", "correct answers, base", "155", sum(r["pass"] for r in base.values()), src, None, INT))
    rows.append(("Main result", "correct answers, table", "101", sum(r["pass"] for r in table.values()), src, None, INT))
    rows.append(("Main result", "correct answers, documentation", "147", sum(r["pass"] for r in docs.values()), "results/scores/heldout_base_docs.jsonl", None, INT))
    ref = field(S + "summary_base_table.json", "paired")
    for what, p, v, w in zip(("table - base", "interval, low", "interval, high"), ("-11.0", "-15.7", "-6.3"),
                             paired(b, t), (ref["diff"], *ref["ci95"])):
        rows.append(("Main result", what + " (from the scores)", p, v, src, w, PP))
    pub = sorted(task_ids("heldout") & set(b))
    pb_, pt_ = {i: b[i] for i in pub}, {i: t[i] for i in pub}
    rows.append(("Main result", "published held-out tasks", "125", len(pub), "tasks/", None, INT))
    rows.append(("Main result", "public tasks: base, %", "37.9", float(np.mean(list(pb_.values()))), src, None, PCT))
    rows.append(("Main result", "public tasks: base + table, %", "22.9", float(np.mean(list(pt_.values()))), src, None, PCT))
    for what, p, v in zip(("table - base", "interval, low", "interval, high"), ("-14.9", "-20.8", "-9.6"), paired(pb_, pt_)):
        rows.append(("Main result", "public tasks: " + what, p, v, src, None, PP))
    ref = field(S + "summary_base_docs.json", "paired")
    for what, p, v, w in zip(("docs - base", "interval, low", "interval, high"), ("+58.1", "+50.8", "+65.2"),
                             paired(b, d), (ref["diff"], *ref["ci95"])):
        rows.append(("Main result", what + " (from the scores)", p, v, "results/scores/heldout_{base,base_docs}.jsonl", w, PP))
    dev = task_ids("dev") & {k[0] for k in scores("g0")}
    rows.append(("Gate and screen", "published gate tasks", "70", len(dev), "tasks/", None, INT))
    hc = "results/phase2_p3a/hand_check_train.jsonl"
    found = [json.loads(line)["findings"] for line in read(hc).splitlines()]
    kinds = ("test accepts", "version claim", "reference_solution lacks")
    has = [[any(x.startswith(k) for x in fs) for k in kinds] for fs in found]
    rows.append(("Data", "training tasks in the quality sample", "30", len(found), hc, None, INT))
    rows.append(("Data", "of these with a defect of the three kinds", "12", sum(map(any, has)), hc, None, INT))
    for what, p, v in zip(("share, %", "interval, low (Wilson)", "interval, high"), ("40", "25", "58"), (12 / 30, *wilson(sum(map(any, has)), len(found)))):
        rows.append(("Data", "defects: " + what, p, 100 * v, hc, None, f(0)))
    for j, (what, p) in enumerate((("test accepts a trivial answer", "5"), ("wrong version claim", "5"), ("reference lacks an import", "4"))):
        rows.append(("Data", "defects: " + what, p, sum(h[j] for h in has), hc, None, INT))
    b0 = item_means(base, "A", (0,))
    rows.append(("Main result", "base, first sample only, %", "34.1", float(np.mean(list(b0.values()))), src, None, PCT))
    for what, p, v in zip(("docs - base, one sample each", "interval, low", "interval, high"), ("+55.5", "+47.6", "+63.4"), paired(b0, d)):
        rows.append(("Main result", what, p, v, "results/scores/heldout_{base,base_docs}.jsonl", None, PP))
    med = lambda sc, i: statistics.median(r["tokens"] for (j, _, _), r in sc.items() if j == i)  # noqa: E731
    for name, keep, pb, pt in (("lost", lambda i: t[i] < b[i], "1,887", "1,342"), ("tied", lambda i: t[i] == b[i], "2,034", "1,502"),
                               ("won", lambda i: t[i] > b[i], "1,689", "1,990")):
        ids = [i for i in b if keep(i)]
        for arm, sc, p in (("base", base, pb), ("table", table, pt)):
            v = statistics.median(med(sc, i) for i in ids)
            rows.append(("Failure analysis", f"median answer length, {name} items ({len(ids)}), {arm}", p, float(int(v + 0.5)), src, None, SEP))
    six = {k[0] for k in scores("heldout_v2mini_peek")}
    for what, sc, p in (("base", base, "15"), ("table", table, "3"), ("table with unused rows silenced", scores("heldout_silent_peek"), "5"),
                        ("second recipe", scores("heldout_v2mini_peek"), "11")):
        sel = [r["pass"] for k, r in sc.items() if k[0] in six]
        assert len(sel) == 18, (what, len(sel))
        rows.append(("Second recipe", f"six-item look: {what}, of 18", p, sum(sel), "results/scores/", None, INT))
    for name, file, cond, p, w in (("gate, no docs", "g0", "A", "45.5", field(G0, "pooled > pass1_A")), ("gate, docs", "g0", "B", "81.8", field(G0, "pooled > pass1_B")),
                                   ("screen, no docs", "screen", "A", "35.7", field(SC, "pooled > pass1_A")), ("screen, docs", "screen", "B", "80.6", field(SC, "pooled > pass1_B")),
                                   ("screen, retrieved docs", "screen_retriever", "R", "45.9", field(R, "all > pass1_R"))):
        rows.append(("Gate and screen", name + " (from the scores), %", p, float(np.mean(list(item_means(scores(file), cond, (0,)).values()))), f"results/scores/{file}.jsonl", w, PCT))
    nll = {a: field(f"looptable/results/loopie/final/{a}/eval.json", "heldout_nll") for a in ("base", "table_2e18", "lora")}
    ppl = lambda a, lo, hi: np.exp(sum(x[0] for x in nll[a][lo:hi]) / sum(x[1] for x in nll[a][lo:hi]))  # noqa: E731
    for arm, p in (("table_2e18", "+7.9"), ("lora", "+11.4")):
        g = np.mean([1 - ppl(arm, lo, lo + 500) / ppl("base", lo, lo + 500) for lo in (0, 500)])
        rows.append(("LoopTable 2", f"mean gain of {arm} (from the per-passage losses), %", p, float(g), f"looptable/results/loopie/final/{{base,{arm}}}/eval.json",
                     field(L2, f"arms > {arm} > heldout_gain > mean > gain"), PP))
    return rows


def main():
    text = "".join(read(p) for p in ("ARTICLE.md", "README.md", "looptable/README.md"))
    bad, md = [], collections.OrderedDict()
    n = 0

    def row(section, what, printed, path, ptr, ok, note=""):
        nonlocal n
        n += 1
        if not ok:
            bad.append(f"{section}: {what}: printed {printed}, {path} [{ptr}] {note}")
        if printed not in text:
            bad.append(f"{section}: {what}: {printed} does not occur in the text")
        md.setdefault(section, []).append(f"| {what} | {printed} | `{path}` | `{ptr}` |".replace("|T4|", "\\|T4\\|"))

    for section, what, printed, path, ptr, fmt in VALUES:
        v = show(field(path, ptr), fmt)
        row(section, what, printed, path, ptr, v == printed, f"gives {v}")
    for section, what, printed, value, src, ref, fmt in recomputed():
        ok = show(value, fmt) == printed and (ref is None or abs(value - ref) < 1e-9)
        row(section, what, printed, src, "recomputed", ok, f"gives {value}, summary file {ref}")
    for what, path, ptr, want in FLAGS:
        n += 1
        if field(path, ptr) != want:
            bad.append(f"flag: {what}: {field(path, ptr)} instead of {want}")
    for what, path, quote in SETTINGS:
        n += 1
        if quote not in read(path):
            bad.append(f"setting: {what}: {quote!r} not in {path}")
    print(f"{n} rows checked, {len(bad)} problems")
    for b in bad:
        print("  " + b)
    if "--write" in sys.argv and not bad:
        out = ["# Where every number comes from", "",
               "Written by `python scripts/check_numbers.py --write`, which also rechecks each row. \"Field\" is the path inside the",
               "JSON file; \"recomputed\" means the script computes the value again from per-answer scores or per-passage losses.",
               "Rates and differences are stored as fractions and printed as percent or points.", ""]
        for section, rows in md.items():
            out += [f"## {section}", "", "| number | printed | file | field |", "|---|---|---|---|", *rows, ""]
        out += ["## Verdicts quoted in words", "", "| statement | value | file | field |", "|---|---|---|---|",
                *[f"| {w} | {v} | `{p}` | `{k}` |" for w, p, k, v in FLAGS], "",
                "## Settings", "", "Numbers of the setup, fixed before the runs. The script checks that the file contains them.", "",
                "| setting | file |", "|---|---|", *[f"| {w} | `{p}` |" for w, p, _ in SETTINGS], ""]
        with open(os.path.join(ROOT, "NUMBERS.md"), "w", encoding="utf-8", newline="\n") as fh:
            fh.write("\n".join(out))
        print("wrote NUMBERS.md")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
