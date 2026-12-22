# Teaching a frozen model new library facts through an external n-gram table: a negative result

[Kadir Gökhan Çalkap](https://calkaplabs.com/kadir-gokhan-calkap), December 2026

**Short version.** We attached a trainable hashed n-gram table to a frozen language model and trained it so that the
model would answer coding questions about new library versions as if it had the documentation in front of it. It did
the opposite. On 164 held-out tasks the share of correct answers fell from 31.5 % to 20.5 % (-11.0 points, 95 %
interval -15.7 to -6.3). Putting the right documentation into the prompt of the same model raised it to 89.6 %. The
training loss looked good the whole time. This article lists what we did, what worked, what did not, and why we think
it failed. All criteria were written down before the runs they judge; where we departed from them, we say so.

Every number here can be traced to a saved file: see [NUMBERS.md](NUMBERS.md) and
[scripts/check_numbers.py](scripts/check_numbers.py).

## 1. Findings at a glance

| # | question | result | verdict |
|---|---|---|---|
| 1 | Does documentation in the prompt help this model on new APIs? | dev tasks: 45.5 % to 81.8 %, +36.4 points [+26.3, +46.5]; wrong documentation does not help | yes |
| 2 | Does the trained table help without documentation? | held-out: 31.5 % to 20.5 %, -11.0 points [-15.7, -6.3] | **no, it harms** |
| 3 | How far is that from the ceiling? | held-out with hand-picked documentation: 89.6 %, +58.1 points [+50.8, +65.2] | the gap stays open |
| 4 | Does a more careful training recipe repair the table? | six-item look: 11 of 18 correct, against 15 of 18 without any table | no sign of a gain |
| 5 | Can n-gram keys carry a fact from one task to another? | the right token recurs under the same key in 49.2 % of cases, but 90.7 % of the entries under those keys point elsewhere | mostly no |
| 6 | Would a perfect table at this place help if the model also learned to read it? | recovers 0.100 of the documentation effect; a LoRA without any table recovers 0.086 | **no, stopped** |
| 7 | Does simple document retrieval keep the gain? | 0.23 of it over all tasks (bar: 0.5); 0.62 on the 52 tasks whose library was in the store | **failed its bar** |
| 8 | Can an external table help another frozen model with general text? | 7.9 % lower perplexity, no damage found; a LoRA reached 11.4 %; larger tables added nothing | yes, but LoRA was better |

Rows 1 to 7 are one project on one model. Row 8 comes from an earlier project, LoopTable, on two other models
(section 8).

## 2. The question

A language model does not know libraries released after its training. The usual remedies are to put documentation into
the prompt, or to fine-tune. We asked about a third way: leave the model frozen and add an external table, trained
once, that holds the new facts. The table is addressed by the last few tokens, so reading it is cheap, and it can sit
in main memory or on disk. The Engram work (DeepSeek, [arXiv 2601.07372](https://arxiv.org/abs/2601.07372)) trains such
a memory together with the model. We tried to add one afterwards, to a model that never learned to use it.

The practical goal was a model that writes correct calls to current library versions without being shown the docs.

## 3. Setup

### The model

The base is **Inkling 2 Mini** (Thinking Machines, Apache-2.0), a mixture-of-experts model that runs its layers 6 to 17
three times per token ("looped"). We used it in 4-bit form (the `UD-Q4_K_XL` GGUF by Unsloth) and it was **not the
original release**. It is a merged model: in an earlier step we had merged two public, third-party Apache-2.0 LoRA
adapters into the 4-bit file, each at full strength. The first,
[`nokeepai/Inkling-2-Mini-Prime-LoRA`](https://huggingface.co/nokeepai/Inkling-2-Mini-Prime-LoRA) (revision 6e072ba),
shortens the reasoning. The second changes how the model responds to requests it would otherwise decline. That
behaviour is not a subject of this article, so we do not name the adapter; we did not measure whether it affects the
results below. Every arm run on our model in sections 4 to 7 uses this same merged file (SHA-256
`5f99edb413a22d1bbcca17b23d2af55e65bc19e97840be86b2d00245c7d5af60`), so the differences between arms do not come from the
merge. The absolute pass rates belong to this file and not to the original Inkling 2 Mini. We do not publish the
merged file.

### The table

- For each position, the last 2, 3 and 4 tokens are hashed, four times each, into 12 rows. Each of the 12 columns has
  2^20 rows of 64 values.
- The rows are projected to a key and a value. A gate compares the key with the hidden state and decides how much of
  the value is added. The gate starts nearly closed (bias -4) and the value projection starts at zero, so an untrained
  table changes nothing.
- The result is added once per token to the output of layer 5, the entry of the loop. Every pass starts from that state.
- The model's own weights never change.

### Training by self-distillation

There are no human labels. The **teacher** is the same model with the documentation in its prompt; the **student** is
the model with the table and without the documentation. Both read the same text, and the student is trained to match the
teacher's 32 most likely next tokens at every position. If this works, the table learns what the documentation
would have added.

### Evaluation

- Each task asks for a short piece of code against a named library version. The code is run, and a hidden check decides
  pass or fail. The measure is **pass@1**, the share of answers that pass.
- **164 held-out tasks**: 74 for Blender, Django and Python, set aside at the start, and 90 for nine further libraries,
  written for evaluation only.
- Three samples per task and arm, with the same seeds, sampling settings and engine (a patched llama.cpp).
- Intervals are 95 % paired bootstrap intervals over tasks.

### Preregistration

For each experiment we wrote down the question, the settings, the measure and the decision rule, and committed the
file before the run. They are in [prereg/](prereg/README.md), amendments included. The commit history that proves the
order is in a private repository, so an outside reader has to take the order on trust; the README there lists the
original commit times and hashes.

## 4. First check: is there anything to teach?

If documentation in the prompt did not help, there would be nothing for the table to learn. So we tested that first.

**Gate, 99 development tasks, one sample each.** Without documentation 45.5 %, with it 81.8 %. The documentation of a
different task from the same library gave 41.4 %, so a longer prompt with similar text does not explain the gain (right
against wrong documentation: +40.4 points [+31.3, +49.5]). The rule asked for at least 5 points. **Passed.**

**Screen, 196 tasks in six domains.** From 35.7 % to 80.6 %, +44.9 points [+36.7, +52.6]. Even with the
documentation, 38 tasks still failed. These tasks were used for later choices and never for a final claim.

One caution applies to both, and to the ceiling in section 6: the documentation was a short extract picked for that
very task. It shows what the model can do with the right text, not what a search system would find.

## 5. The training data

An API model, **DeepSeek-V4.1-Flash**, wrote the tasks from sections of official documentation, and every task had to
prove itself by running:

1. Each call produced up to five tasks with a setup, a check, a reference answer and an outdated answer.
2. A task was kept only if its reference passed, an empty answer failed, the outdated answer failed, and it shared no
   sequence of 13 words with an evaluation task (common boilerplate aside). Everything ran in containers without
   network access.
3. DeepSeek answered each kept task three times with the documentation in the prompt. Answers that failed were
   dropped.
4. The passing answers were rewritten in the style of our base model, because the student should train on text that looks
   like its own. The rewritten answers were run again.

| step of the main run | count |
|---|---|
| task-writing calls | 403 |
| tasks written | 1,966 |
| tasks kept | 1,185 |
| answers written / passing | 3,555 / 3,420 |
| rewritten with a valid form | 3,303 |
| kept after the last filters | 3,156 |

Of the dropped tasks, 647 failed their own reference check, 75 accepted the outdated answer, 4 accepted an empty
answer and 74 overlapped with an evaluation set. With two small trial runs the training set has 1,220 tasks, 3,336
texts and 1,195,609 tokens. The API cost was 6.60 USD.

**What worked.** The pipeline ran automatically at low cost, and running every reference caught about a third of the
written tasks. With the same documentation, DeepSeek also solved more of 191 screen tasks (92.9 %)
than our base model (80.6 %), so it was a reasonable author.

**What did not, first: the rewriting step.** We measured how surprising each kind of text is to the teacher (mean negative
log-likelihood per token; lower is more natural to it): 0.364 for its own answers, 0.588 for the raw DeepSeek
answers and 0.657 for the rewritten ones. The rewriting made the texts *less* like the model's own. Our
preregistration said to stop and report before the full teacher run in this case. We stopped, looked at it, and went on
with the rewritten texts anyway. That was a judgement call, and it is one of the possible reasons for the failure below.

**What did not, second: the quality of the tasks.** Running the code does not show that a task is a good one. After the
experiments, an AI agent read a random sample of 30 kept training tasks (none from Blender or Redis), without running code. **12 of the 30 (40 %, 95 %
interval 25 to 58 %) had at least one real defect**: in 5 the test also accepts a hard-coded or echoed answer, in 5 the
description names the wrong version for the change, and in 4 the reference lacks an import that only the test supplies.
So some training tasks did not test what they claim, and some taught an API that was not new. This may have contributed
to the failure of the table. We did not test that, for example by training on a cleaned set, so it is a possible cause
and not a proven one.

## 6. The main result

The teacher pass gave 1,198,945 training positions. The table trained for 840 steps (two epochs). On training tasks held
back for validation, the distance to the teacher (KL divergence, 59,407 positions) fell from 0.222 to 0.119, almost by
half. Then we ran the held-out tasks.

| arm, 164 held-out tasks | samples per task | pass@1 | difference to the base | tasks better / worse |
|---|---|---|---|---|
| base model | 3 | 31.5 % (155 of 492) | | |
| **base + table** | 3 | **20.5 %** (101 of 492) | **-11.0 points [-15.7, -6.3]** | 13 / 45 |
| base + documentation in the prompt | 1 | 89.6 % (147 of 164) | +58.1 points [+50.8, +65.2] | 114 / 4 |

The interval lies entirely below zero, which our rule calls "harmful".

The documentation arm has one sample per task and the base has three, which the preregistration planned. Comparing
like with like, with only the first base sample (34.1 %), gives +55.5 points [+47.6, +63.4]. The conclusion does not
change.

| library | base | with table | | library | base | with table |
|---|---|---|---|---|---|---|
| Blender | 12.6 % | 16.1 % | | Polars | 70.0 % | 20.0 % |
| Django | 28.3 % | 18.3 % | | PostgreSQL | 36.7 % | 26.7 % |
| httpx | 56.7 % | 33.3 % | | Python | 62.7 % | 45.3 % |
| MCP SDK | 0.0 % | 10.0 % | | Redis | 6.7 % | 3.3 % |
| Open3D | 0.0 % | 0.0 % | | Rust | 53.3 % | 26.7 % |
| PE tools | 26.7 % | 6.7 % | | YARA-X | 16.7 % | 13.3 % |

Most libraries have only 10 tasks, so single rows are weak evidence. The pattern is still clear: the largest losses are
where the base model was already good.

**Was it a bug?** We looked for one and did not find it. The trained table gives nearly the same next-token
probabilities in our training code and in llama.cpp: the mean difference in log-probability is 0.051 with the table and
0.065 without it, and the top choice agrees in 98.2 % and 98.0 % of positions. Reading a text in one pass and generating it
token by token also agree. For honesty: the saved check files say `"pass": false`, because the first bound we wrote was
stricter than the engine's own rounding, even with no table attached. We judge the check against that no-table baseline.

## 7. Why it failed

### 7.1 The table taught confidence, not facts

| in 492 answers per arm | base | with table |
|---|---|---|
| failures caused by a name that does not exist | 133 | 218 |
| of these, names that occur nowhere in the training texts | 59 | 122 |
| answers that used up the reasoning budget | 7 | 23 |

With the table the model invented more function and argument names, and most of the extra ones did not come from the
training texts. On the tasks it lost, its answers also became shorter: the median fell from 1,887 to 1,342 tokens. (On
tied tasks it fell from 2,034 to 1,502; on the 13 tasks it won it rose from 1,689 to 1,990.)

Our reading is this. The teacher writes with the documentation in view, so it is sure of itself and does not hesitate.
The student sees the same text without the documentation. What it can copy everywhere is the *manner* of someone who has
looked things up. The facts behind that manner are rare in the text and hard to reach through a key of two to four tokens.
This explanation fits the numbers, but we did not test it separately.

Missing coverage is not the reason. On the 140 tasks whose API names all occur in the training texts, the table still
lowered pass@1 from 34.0 % to 20.2 %.

### 7.2 The validation loss measured the wrong thing

Validation KL almost halved while the pass rate fell by a third. KL averages over all tokens, and most tokens
carry style, not library facts. A table can win on that average and lose where it matters. **We should have scored a few
dozen development tasks by running code before spending the held-out set.** This is the most useful practical lesson of
the project.

### 7.3 A more careful recipe did not show a gain

We tried a second recipe on a small scale: train on the model's own answers for 144 training tasks, and follow the
teacher only where it is sure, disagrees with the model, and names something that occurs in the verified answer.
Everywhere else the target is "change nothing". Only 1,080 of 171,738 positions (0.63 %) passed that filter, which
shows how thin the factual signal is.

| six held-out tasks x 3 samples | correct of 18 |
|---|---|
| base | 15 |
| first table | 3 |
| first table, rows never touched in training set to zero | 5 |
| second recipe | 11 |

The written rule called 13 or more "promising" and 8 or fewer "not promising", so 11 is in between. The second recipe
undid much of the harm but did not beat having no table. Five of the six tasks were chosen *because* the first table
had lost them, which flatters the base. Six tasks cannot support a claim either way.

### 7.4 Short keys are ambiguous, long keys do not come back

A fact learned in one task helps another only if the same key appears again and points to the same token. We counted
this at the 1,080 teacher positions, against the training texts of all *other* tasks:

- With the best mix of key types that needs no library label, the right pair of key and token occurs elsewhere in 49.2 %
  of cases [45.2, 53.2]. That is above our bar of 30 %.
- Under those same keys, 90.7 % of the stored continuations are a *different* token, far above our bar of 50 %. The right
  token is the most common one in only 10.4 % of cases.
- Counted strictly, only among the filtered positions of other tasks, the pairs recur in 12.7 % (2 tokens), 8.1 %
  (3 tokens) and 5.5 % (4 tokens) of cases.

One bar was met and one was not. Our rule had no name for that outcome, and we went on to the test that could settle
the matter.

### 7.5 Even a perfect table at this place would not help

A table at the loop entry can at best write what the model itself would have there if it had read the documentation. So
we skipped the table and inserted exactly those states ("oracle states"), taken from a run with the documentation. We
measured the share G of the documentation effect that comes back at 1,299 positions in 96 tasks the readers had never
seen (0 = no documentation, 1 = full documentation).

| condition | G |
|---|---|
| oracle states, frozen model | 0.005 |
| states from the wrong documentation, frozen model | 0.006 |
| documentation in the context, but entry states of the run *without* it | 0.980 |
| oracle states + a LoRA trained to read them | 0.100 |
| the same LoRA with wrong-documentation states | 0.097 |
| the same LoRA with plain states | 0.096 |
| a LoRA trained without any oracle states | 0.086 |

The third row explains the others. The documentation works by being *looked at* through attention inside the loop. The
state at the loop entry carries almost none of it. Teaching the model to read that state gained 0.015 [0.006, 0.023]
over a LoRA alone. We had set 0.15 as the bar to go on and 0.05 as the line to stop. **We stopped.**

This closes the design we built: a table at the entry of the loop in this model. It does not show that external memory
fails at other places, or in models trained together with their memory.

### 7.6 Retrieval: a partial success that failed its bar

If looking at the documentation is what works, the obvious step is to search for it. Our first retriever finds library
names in the prompt, ranks passages by keywords (BM25) and adds up to four of them. A task's own extract was never
available to it.

| 196 screen tasks, one sample | no documentation | retrieved | hand-picked | gain from retrieval | share of the gain kept |
|---|---|---|---|---|---|
| all | 35.7 % | 45.9 % | 80.6 % | +10.2 points [+3.1, +17.3] | 0.23 |
| 52 tasks, library in the store | 7.7 % | 53.8 % | 82.7 % | +46.2 points [+32.7, +59.6] | 0.62 |
| 144 tasks, library not in the store | 45.8 % | 43.1 % | 79.9 % | -2.8 points [-9.7, +4.2] | -0.08 |

The bar was 0.5 over all tasks, so **it failed**. We had official documentation for only 12 of the 45 libraries. Where the
documentation existed, simple keyword search kept more than half of the gain, although with 52 tasks that is not
certain (distance to the half-way mark: +8.7 points [-4.8, +21.2]). Where it did not exist, retrieval brought nothing.

## 8. Earlier work: LoopTable

Before this project we tested the idea on two smaller looped models. Code, preregistrations and results are in
[looptable/](looptable/README.md).

**Round 1: new facts, Ouro-1.4B. Negative.** The model had to answer questions about 800 invented people whose
biographies the trained arms had read.

| arm | single-fact questions correct | WikiText perplexity | ARC-Easy |
|---|---|---|---|
| base | 0.2 % | 14.1 | 78.4 % |
| facts in the prompt | 100.0 % | | |
| table | 13.2 % | 261.7 | 34.6 % |
| LoRA | 10.3 % | 358.0 | 50.8 % |

The table gained +13.0 points [+11.9, +14.0] against a bar of 20 points. Both trained arms badly damaged general
language ability. Allowing the table to act only on n-grams seen in training brought perplexity back to 19.5 but cut the
answers to 8.0 %, and that check failed too.

**Round 2: general text and code, Loopie-6B-A0.6B in 4 bits. Positive, with limits.** Here the table learned from
10,485,760 tokens of ordinary text and code, and the measure was perplexity on 1,000 held-out passages.

| arm | perplexity reduction (mean of text and code) | WikiText perplexity, ratio to base | ARC-Easy | MMLU |
|---|---|---|---|---|
| table, 2^18 rows per head | +7.9 % [+7.5, +8.4] | 0.91 | +1.2 | -0.4 |
| table, 2^20 rows per head | +7.8 % | | | |
| table, 2^22 rows per head | +7.8 % | | | |
| LoRA, rank 16 | +11.4 % [+10.8, +12.0] | 0.86 | -1.2 | -2.6 |

- The bar was 3 %, and no damage beyond the set limits was found: **both main hypotheses held**.
- **A larger table did not help.** Sixteen times more rows changed the gain by -0.11 points [-0.21, +0.00]. That
  hypothesis failed, and with it the claim we had hoped to make, that a big table on disk gives more.
- Reading the largest table from the SSD cost no measurable speed (19.9 against 19.8 tokens per second).
- **The LoRA gained more** from the same data. Its MMLU change is a little worse, but within the noise.
- The gain does come from the rows: with the rows reset, 0.10 of it was left; with the rows shuffled, 0.04.

Taken together: a table added afterwards picked up the statistics of ordinary text. It did not pick up specific facts
in a usable way, in either project.

## 9. What worked and what did not

**Worked**

- Documentation in the prompt: the largest effect we measured, in three separate task sets.
- Checking generated tasks by execution, as a first filter. It removes broken tasks, but not weak tests or wrong claims.
- Cheap tests with stop rules. The recurrence count and the oracle test cost far less than another full training run
  would have, and they ended the line of work.
- Training through the 4-bit weights and reading the table in llama.cpp with matching results.
- LoopTable round 2: a small table that lowers perplexity without measured damage.

**Did not work**

- The table as a store for library facts (sections 6 and 7), and for invented biographies (section 8).
- Validation KL as a guide.
- Rewriting the training texts into the model's style.
- Execution as the *only* quality check on generated tasks (section 5).
- Larger tables at a fixed amount of training data.
- Our first retriever, measured over all tasks.

## 10. Limitations

- **No LoRA was trained on the same data in the main experiment.** It was planned, together with a control table that
  uses single-token keys, and we did not run either after the table had failed. So we cannot say whether an ordinary
  adapter would have failed as well. The harm may come from the training signal and not from the table.
- **One base model**, 4-bit and merged from public adapters (section 3), and one training run with one seed. The
  intervals cover the choice of tasks and the sampling, not the variation between training runs.
- **One data pipeline.** One API model wrote all training tasks and texts. Their style is known to fit poorly, and an AI
  agent found a real defect in 12 of 30 sampled tasks (section 5).
- **The evaluation tasks were written with an AI assistant** and checked by execution. They are short, built around API
  changes, and not a sample of real programming work. The hand-picked documentation makes the ceiling optimistic. Some of
  the tasks can also be solved with older APIs ([tasks/README.md](tasks/README.md#known-weaknesses)).
- **General coding ability with the table was not measured.** The planned guard test (40 tasks) was not run.
- The retriever and the screen use one sample per task.
- Five of the 196 screen tasks need a local security test application. They count in the totals but are not
  released, and their rows carry neutral ids.
- We also wrote a tool that checks generated names against the installed library. It has **no valid result**, so we
  report nothing about it.

## 11. Departures from the preregistrations

1. **The gate was stopped early.** After the first sample showed +36.4 points, the run was ended to save GPU time. The
   plan only allowed stopping early for failure. The rule was then applied to the complete first sample.
2. **A stop rule was overridden.** The rewritten texts failed their check and the full teacher run went ahead anyway
   (section 5).
3. **Planned arms were not run**: the LoRA, the single-token control and the general-coding guard (section 10).
4. **2,009 of 3,555 answers were scored twice**, because the container software had crashed during the first scoring. Only
   answers with that system error were scored again. This concerns training data, not evaluation.
5. **The numerical bound of the engine check** was too strict and was replaced by a comparison with the no-table
   baseline (section 6).
6. **The recurrence count ended between its rules** (section 7.4) and we continued.

## 12. What we would do next

- Work on retrieval: official documentation for more libraries first, then better ranking. The numbers in section 7.6 say
  that coverage is the first problem.
- If an adapter is trained on this signal at all, start with a plain LoRA on the same data, the comparison missing here.
- Score a small development set by execution at every checkpoint, and never select on KL alone.
- Read a sample of generated tasks *before* training on them, and test each check against trivial answers.
- Not return to a table at the loop entry of a frozen model. External memory looks more promising where the model is
  trained together with it, which we have not tested.

## 13. Reproducing this

[docs/REPRODUCE.md](docs/REPRODUCE.md) has the details. In short:

- **The numbers** can be rechecked on any computer from the saved scores: `python scripts/check_numbers.py`.
- **The tasks** are in [tasks/](tasks/): 125 of the 164 held-out tasks and 70 of the 99 development tasks of the gate. All were
  run again in containers before release. One reference solution (`heldout/rust/io-pipe-merged`) failed in the published
  image, which ran under emulation, and passed in a native container; [tasks/README.md](tasks/README.md) explains why.
  Left out are
  - the Blender and Redis tasks, for licence reasons;
  - the screen tasks, because they were not verified again and many need their own toolchains;
  - the training tasks, because of the defects described in section 5.
- **What to compare a rerun with.** On the 125 published tasks the base model scored 37.9 % and the model with the table
  22.9 %, a difference of -14.9 points [-20.8, -9.6]. Use these figures, not those in section 6.
- **The evaluation** can be rerun with the code here, but not exactly: the merged base file, the trained table and the
  rewritten training texts are not published. With the original Inkling 2 Mini the absolute pass rates will differ.

## 14. How this work was made

The author set the questions, chose the direction and made the decisions to go on or stop. An AI coding assistant
(Claude, by Anthropic) wrote most of the code, wrote the evaluation tasks, ran the experiments, reviewed the failure and
drafted this article. DeepSeek-V4.1-Flash wrote the training tasks and answers. No outside researcher has reviewed the
work. This is why the per-answer scores and the check script are included.
