# Magnetar

**An external n-gram table, trained afterwards for a frozen language model, was meant to teach it new library facts. It
made the model worse. This repository holds the article, the code, the preregistrations and the results.**

> **Status: research code, closed at the result below.** Negative and positive results are reported side by side.
> Nothing here is a finished tool.

Read the full account in **[ARTICLE.md](ARTICLE.md)**.

## Main result

One base model, 164 held-out coding tasks on new library versions. Each answer is run, and a hidden check decides.

| arm | samples per task | correct | difference to the base (95 % interval) |
|---|---|---|---|
| base model | 3 | 31.5 % | |
| **base + trained table** | 3 | **20.5 %** | **-11.0 points [-15.7, -6.3]** |
| base + hand-picked documentation in the prompt | 1 | 89.6 % | +58.1 points [+50.8, +65.2] |

What the follow-ups showed:

- The table made the model invent more names (133 to 218 failures). It did not transfer the facts.
- The training loss improved the whole time, so it was a poor guide.
- Even perfect table contents at this place in the model would have helped by only 0.015 of the documentation effect
  over a plain LoRA. We stopped there.
- Simple document retrieval kept 0.23 of the gain over all 196 screen tasks and missed its bar of 0.5. On the 52 tasks
  whose library was in the store it kept 0.62.
- In an earlier project ([looptable/](looptable/README.md)), a table trained on ordinary text lowered another
  model's perplexity by 7.9 %, and a LoRA by 11.4 %.

**Limits, in short:** one base model (a 4-bit file with two public adapters merged in, see
[ARTICLE.md, section 3](ARTICLE.md#3-setup)), one training run, one data pipeline, and no LoRA trained on the same data
in the main experiment. The full list is in [section 10](ARTICLE.md#10-limitations).

## What is in the repository

| path | contents |
|---|---|
| [`ARTICLE.md`](ARTICLE.md) | what we did, what worked, what did not, and why |
| [`NUMBERS.md`](NUMBERS.md) | every number with its file and field |
| [`docs/REPRODUCE.md`](docs/REPRODUCE.md) | how to recheck the numbers and rerun the parts that can be rerun |
| [`prereg/`](prereg/README.md) | preregistrations with their amendments |
| [`results/`](results/README.md) | result files and per-answer scores (no answer texts) |
| [`tasks/`](tasks/) | 125 of the 164 held-out tasks and 70 of the 99 development tasks ([what is left out](ARTICLE.md#13-reproducing-this)) |
| `table/` | the table: hash, read head, training through 4-bit weights, export to GGUF |
| `scripts/` | training, evaluation, data pipeline, retriever, number check |
| `patches/`, `tools/` | the llama.cpp patch that reads the table, and the teacher tool |
| [`looptable/`](looptable/README.md) | the earlier project on two smaller models |


## Check the numbers

Any computer, no GPU, Python 3.11 or newer:

```bash
pip install numpy
python scripts/check_numbers.py
```

It compares every printed number with its result file, and recomputes the main rates, differences and intervals from
the per-answer scores. The tests of the table code also run on a CPU:

```bash
pip install torch pytest
python -m pytest tests
```

Rerunning the evaluation needs a GPU, Docker and a base model: [`docs/REPRODUCE.md`](docs/REPRODUCE.md).

## Credit

The hashed n-gram table follows **Engram** (DeepSeek, [arXiv 2601.07372](https://arxiv.org/abs/2601.07372)), and its hash
follows the implementation in [llama.cpp](https://github.com/ggml-org/llama.cpp). The base model is Inkling 2 Mini by
Thinking Machines. This is an independent project, not affiliated with any of them. All third-party material is listed
in [`NOTICE`](NOTICE). Code, evaluation tasks and article were made with an AI coding assistant
([section 14](ARTICLE.md#14-how-this-work-was-made)).

## Licence and citation

Apache-2.0 (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)). To cite this work, see [`CITATION.cff`](CITATION.cff).
Author: [Kadir Gökhan Çalkap](https://calkaplabs.com/kadir-gokhan-calkap), Calkap Labs (<https://calkaplabs.com>). Contact: support@calkaplabs.com.
