# Preregistrations

Each file was committed before the run it judges, and amendments are dated inside the file. The documentation gate has one
amendment written *after* its first result was known, and it says so.

**These are edited copies.** The originals are in a private repository. We changed names, paths and internal wording, removed
references to internal notes and accounts, and changed no question, setting, criterion, rule or reported number. One
sentence about the spending limit of an API key was removed. Because of the edits, the hashes below do not match the copies.
They identify the originals, in case they need to be shown later. Times are UTC+3.

| file | subject | first commit | last commit (amendments) | SHA-256 of the original |
|---|---|---|---|---|
| [`phase2_g0.md`](phase2_g0.md) | the documentation gate (99 tasks) | 2026-11-29 19:32 (`f307658`) | 2026-11-29 23:04 (`06ea5a4`) | `fa67eb01ea3542be35cd838b123cb7a7b06ee7079166b7aefa25ccdd52d5d97c` |
| [`phase2_screen.md`](phase2_screen.md) | the screen (196 tasks) | 2026-11-30 01:07 (`fbaed0d`) | 2026-11-30 01:07 (`fbaed0d`) | `9d480a75c46ccf86f55e2877fe311cc1f3ae566157951e080b6c305ccdbc1bc7` |
| [`phase2_s_trial.md`](phase2_s_trial.md) | data pipeline, trial | 2026-11-30 11:45 (`cb0174f`) | 2026-12-02 00:36 (`8707baf`) | `a6b4f6e2eb03a0696c5b8b34986ef7216b0eba5e6f9c3fce477a91d0626b3d24` |
| [`phase2_s_run.md`](phase2_s_run.md) | data pipeline, main run | 2026-12-02 01:01 (`8555b6a`) | 2026-12-02 12:12 (`40dfc40`) | `c94e711a77284d8301b65422ee8694db7cee59eeb77acec46c3ab821f87e4779` |
| [`phase2_teacher.md`](phase2_teacher.md) | teacher probabilities and the text fit check | 2026-12-02 13:03 (`3293004`) | 2026-12-02 15:52 (`451fec8`) | `f4b9269dbd7f1f1c0d0df506b38d50f20b7ac392a58ec89d1476580b27af97bf` |
| [`phase2_s_train.md`](phase2_s_train.md) | table training and held-out evaluation | 2026-12-02 16:52 (`8c174e6`) | 2026-12-02 19:40 (`46aad82`) | `5eaa4c367b2eb85f2510224ce5d31931451c0af99a932e87d9ac5a98982691a1` |
| [`phase2_s_v2_mini.md`](phase2_s_v2_mini.md) | second recipe, six-task look | 2026-12-03 16:51 (`9d7583e`) | 2026-12-03 16:51 (`9d7583e`) | `0ffcbd14e329ca016b8807a3611ebe089f9709a0f183f1a7adcbb5a94fc0cce5` |
| [`inject_retriever_v0.md`](inject_retriever_v0.md) | retriever | 2026-12-03 20:14 (`885e998`) | 2026-12-03 20:14 (`885e998`) | `df03c773201fff5c1016cfe27b2c8849965a061286e0fa78c714f2e7e83e20e9` |
| [`phase2_tl_stage0.md`](phase2_tl_stage0.md) | key recurrence | 2026-12-04 00:54 (`80c1236`) | 2026-12-04 00:54 (`80c1236`) | `63c3508d4443cc8e3e7c619b21cb9d7b3e6b6ac7143d84d28813dd91cf920106` |
| [`phase2_tl_stage1.md`](phase2_tl_stage1.md) | reader oracle | 2026-12-04 01:25 (`e37c69e`) | 2026-12-04 01:25 (`e37c69e`) | `93266879f8c7108e231a75cae14d3690187ae496ec33823008c4e0e91b39e7ef` |
| [`looptable/prereg/first.yaml`](../looptable/prereg/first.yaml) | LoopTable round 1 | 2026-11-23 07:21 (`b5f5de2`) | 2026-11-23 07:55 (`5c46024`) | `56e27d1f9fcbf5ab469e45d4b3e03696dc91aa29e9a7307e85e0d62c049099a6` |
| [`looptable/prereg/followup.yaml`](../looptable/prereg/followup.yaml) | LoopTable round 1, follow-up checks | 2026-11-23 12:59 (`bbb6aca`) | 2026-11-23 12:59 (`bbb6aca`) | `63508af3b1e5ad9255e31005d9e4111888962af9e1aa0197135ea95207c243ef` |
| [`looptable/prereg/loopie.yaml`](../looptable/prereg/loopie.yaml) | LoopTable round 2 | 2026-11-24 03:49 (`43b60c8`) | 2026-11-24 03:49 (`43b60c8`) | `f37b0d2e27c99901f5f7149c1ff24f850b3cf4068b550479c08ee321f65a93cf` |
| [`looptable/prereg/rows_check.yaml`](../looptable/prereg/rows_check.yaml) | LoopTable round 2, rows check | 2026-11-26 10:59 (`25f9ba7`) | 2026-11-26 10:59 (`25f9ba7`) | `5743fafd5d22e44173598b8209f426bde425cedebc58afb79b896f6e5fa464e3` |
| [`looptable/prereg/late_layer.yaml`](../looptable/prereg/late_layer.yaml) | LoopTable round 2, late layer | 2026-11-26 12:38 (`28e81d9`) | 2026-11-26 12:38 (`28e81d9`) | `be76db2a828ae437b5cd3cce9be32557c5f1108cdf69324b14cbf716c7f3cec7` |

## Words used in these files

| word | meaning |
|---|---|
| phase-1 model, `base-model.gguf` | the merged 4-bit base model described in [ARTICLE.md, section 3](../ARTICLE.md#3-setup) |
| G0 | the documentation gate |
| screen | the 196 development tasks in six domains |
| S | the training data set and the table trained on it |
| A, B, C, R | prompt without documentation, with it, with another task's documentation, with retrieved documentation |
| docs pack | the short documentation extract written for one task |
| Engram-Loop | working name of the table at the loop entry |
| Test O | the oracle test, part of the reader oracle file |
| the design notes | internal planning documents, not published |
| check A | the comparison of token-by-token decoding with one-pass reading |

Some files name scripts, logs or folders (`runs/`, `data/`, `scripts/kaggle/`) that are not part of this repository.
