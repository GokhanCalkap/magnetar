# Reproducing this work

| level | needs | what you can check |
|---|---|---|
| 1. Numbers | Python 3.11+, `numpy` | every printed number, main rates and intervals from per-answer scores |
| 2. Table code | plus `torch`, `pytest` | the hash, the read head and the row update on a CPU |
| 3. Evaluation | GPU, Docker, llama.cpp, a base model | the documentation gate, the screen and the held-out evaluation of a model |
| 4. Training | plus training texts you generate yourself | the whole path, not our exact run |

**What cannot be repeated exactly:** the merged base file, the trained tables, the rewritten training texts, the
teacher's records, the training tasks and the documentation they were written from are not published. Generation in parallel slots
is also not bit-reproducible.

The scripts here are the ones that were used, with paths turned into environment variables and internal references
removed. The Windows shell scripts that chained the steps are left out; the commands below replace them and **have not
been run in this form**.

## 1. Numbers

```bash
python scripts/check_numbers.py
```

## 2. Table code

```bash
python -m pytest tests
```

## 3. Evaluation

**Tasks.** They are in [../tasks/](../tasks/). Convert the held-out ones into the files the evaluation script reads:

```bash
python scripts/kgap/from_tasks.py
python scripts/kgap/s_eval.py items
```

This gives 125 of our 164 held-out tasks (no Blender, no Redis). The expected result on these is in
[section 13 of the article](../ARTICLE.md#13-reproducing-this). `scripts/kgap/harness.py` describes the format of a task.

`tasks/` also has 70 of the 99 development tasks of the gate (no Blender), without a conversion for `g0.py`. The screen tasks
are not published: they were not verified again, and many need further local toolchains. The training tasks are not
published because of the defects described in [section 5 of the article](../ARTICLE.md#5-the-training-data).

**Containers.** Model-written code runs in Docker without network access. Do not run it outside a sandbox.

```bash
python scripts/kgap/sandbox.py build
```

The converter sends every task to a container. In our own run the Django and Python tasks ran directly on the
machine, with the same Python and library versions. The variables `KGAP_BLENDER`, `KGAP_PY315` and `KGAP_LIB314` belong to
that mode, which is **not** sandboxed.

`tasks/run_tests.py` is a second, smaller scorer with its own image. It is the one the published tasks were verified with
(one reference, `heldout/rust/io-pipe-merged`, fails when the amd64 image runs under emulation; see
[../tasks/README.md](../tasks/README.md#verification)). Our larger harness above has not been run again in this public form. It needs one line per answer with `id` and `content`.

**Engine.** Build llama.cpp at tag `b12815` with `patches/llama.cpp-engramloop.diff` applied. The patch only matters when the
file contains a table. Start the server with three slots of 32K tokens and the raw completion interface:

```bash
llama-server -m "$BASE_GGUF" --host 127.0.0.1 --port 8087 -c 98304 -np 3 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 \
  -b 2048 -ub 512 --cache-ram 0 --jinja --reasoning-format none --special
```

We ran on a GPU with 12 GB of memory, which needed the experts of layers 0-5 and 18-23 on the CPU:
`-ot "blk\.([0-5]|1[89]|2[0-3])\.ffn_.*_exps.*=CPU"`.

**Held-out evaluation** (condition A = task alone, B = with documentation):

```bash
python scripts/kgap/s_eval.py generate --arm base --conds A --samples 0,1,2
python scripts/kgap/s_eval.py generate --arm base_docs --conds B --samples 0
python scripts/kgap/s_eval.py score --arm base
python scripts/kgap/s_eval.py score --arm base_docs
python scripts/kgap/s_eval.py summary --arms base,base_docs
```

`scripts/kgap/g0.py`, `scripts/kgap/screen.py` and `scripts/inject/screen_retr.py` are the gate, the screen and the retriever
test, included to be read.

## 4. Training

| step | script |
|---|---|
| write, verify, answer, rewrite, filter the training tasks | `scripts/kgap/s_data.py` (needs `OPENROUTER_API_KEY` and documentation sections you collect) |
| token inputs for teacher and student | `scripts/teacher/prep.py build`, then `student` |
| teacher probabilities | `tools/teachercap` (options at the top of the source file) |
| train the table | `scripts/table/train_s.py --arm table --out runs/s_train/table` |
| write the table into a GGUF | `table/export_gguf.py TABLE_DIR BASE_GGUF OUT_GGUF` |
| compare llama.cpp with the training code | `scripts/table/check_patch.py`, `check_decode.py` |
| second recipe | `scripts/table/v2_onpolicy.py` |
| key recurrence | `scripts/table/s0_recurrence.py` |
| reader oracle | `scripts/table/stage1.py` |

| variable | meaning | default |
|---|---|---|
| `BASE_GGUF` | base model file | `models/base-model.gguf` |
| `BASE_HF_DIR` | folder with the base model's `tokenizer.json` and `chat_template.jinja` | `models/base-hf` |
| `LLAMA_TOKENIZE` | llama.cpp's tokenizer program | `llama-tokenize` |

Python packages: `requirements-table.txt`. LoopTable has its own instructions in [../looptable/README.md](../looptable/README.md).
