# LoopTable

The earlier project behind [section 8 of the article](../ARTICLE.md#8-earlier-work-looptable): a trainable hashed n-gram table
added to two frozen looped language models.

## Round 1: new facts (Ouro-1.4B). Negative.

The model answers questions about 800 invented people. The table and the LoRA were trained on the same
biographies. Four loops, single-fact questions:

| arm | correct | WikiText perplexity | ARC-Easy |
|---|---|---|---|
| base | 0.2 % | 14.1 | 78.4 % |
| facts in the prompt | 100.0 % | | |
| table | 13.2 % | 261.7 | 34.6 % |
| LoRA | 10.3 % | 358.0 | 50.8 % |

The table missed its bar of 20 points (+13.0 [+11.9, +14.0]), and both trained arms damaged the model. Two follow-ups:

- Letting the table act only on n-grams seen in training brought perplexity to 19.5 but cut correct answers to 8.0 %.
- The table first seemed to need several loops. A table trained with mixed loop counts did not, so that was an effect of
  the training and not a property of looped models.

## Round 2: general text and code (Loopie-6B-A0.6B, 4 bits). Positive, with limits.

| arm | perplexity reduction, mean of text and code |
|---|---|
| table, 2^18 rows per head | +7.9 % [+7.5, +8.4] |
| table, 2^20 rows per head | +7.8 % |
| table, 2^22 rows per head | +7.8 % |
| LoRA, rank 16 | +11.4 % [+10.8, +12.0] |

No damage beyond the preregistered limits. A larger table did not help, and the LoRA gained more. Only perplexity,
two multiple-choice tests and speed were measured, not the quality of generated text.

## Layout

| path | contents |
|---|---|
| `looptable/` | the table, data generator, training and evaluation for both models |
| `scripts/` | round 1: `final.py`, `analyze.py`, `followup.py`; round 2 in `scripts/loopie/` |
| `prereg/` | preregistrations (edited copies, see [../prereg/README.md](../prereg/README.md)) |
| `results/` | result files; `results/loopie/final/*/eval.json` hold the loss of every passage |
| `tests/` | CPU tests |

## Running

Python 3.12. Models and data go to `LOOPTABLE_DATA` (default `~/looptable-data`). Round 1 uses `pyproject.toml` with the `gpu`
extra; round 2 has its own environment in `envs/loopie/`, because it needs the authors' fork of transformers.

```bash
pip install -e ".[gpu]" pytest
python -m pytest tests/test_data.py tests/test_table.py
python scripts/final.py prereg/first.yaml
python scripts/analyze.py prereg/first.yaml
```

The training scripts refuse to run from a repository with uncommitted changes. Round 2 also checks that the
preregistration has been pushed. The numbers can be rechecked from the main folder with `python scripts/check_numbers.py`.
