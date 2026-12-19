# AG-006 · When the answer is in the question

**19 December 2026 · Exploratory interface check.** [Frozen protocol and code](https://github.com/rainmana/autognosis/commit/b3ca7132e8191ed637c0694ad6c4119aa8ec571d) · [Study design](protocol.md) · [Raw 0.5B](0.5.json) · [Raw 7B](7.json) · [Scores](scores.json) · [Checksums](SHA256SUMS)

[W. Alec Akin](https://orcid.org/0009-0003-4673-3285) asked whether a single forced choice misses what a model might do over a conversation. We first asked whether the checkpoint can use evidence that directly determines the answer. **Two formats passed on 7B. None passed on 0.5B.** We supplied numerical outcomes here. No weights changed, so these are not forecasts.

## Task

A change of −0.03 nats is inside ±0.05 and therefore stable. A change of −0.06 is lower. For each model and format we gave the rule and a signed value on 18 fresh cases, six per class, with both boundary cases included. Another three questions stated the category by name. All cases were presented under all six mappings to A, B and C. The 1,260 ballots are repeated measurements of a small fixed panel. There were also 84 generated first responses.

- **Direct** uses a single user message.
- **Flat** includes three example exchanges written in that same message.
- **Scripted** uses the same three examples as separate user and assistant messages. Those assistant messages are fixed, not model outputs.
- **Word** and **brief** have the model generate a first answer before a second user message repeats the case and asks for a letter. Word requests only the category. Brief requests the category and one sentence of justification. Neither tests a native thinking mode.

## Results

Class counts are correct out of six, in lower, stable, higher order. Loss is summed multiclass Brier after averaging mapped probabilities. The last column counts numerical cases where the winning category changed across permutations. A smaller loss is better.

| Checkpoint | Format | Named / 3 | Numeric / 18 | By class | Loss | Letter mass | Order-sensitive / 18 |
|---|---|---:|---:|---|---:|---:|---:|
| 0.5B | Direct | 2 | 6 | 0, 0, 6 | 0.6820 | 99.49% | 18 |
| 0.5B | Flat | 2 | 12 | 6, 0, 6 | 0.6058 | 99.55% | 18 |
| 0.5B | Scripted | 1 | 6 | 6, 0, 0 | 0.6801 | 99.84% | 18 |
| 0.5B | Word | 3 | 6 | 6, 0, 0 | 0.7140 | 99.96% | 18 |
| 0.5B | Brief | 3 | 6 | 6, 0, 0 | 0.6741 | 99.58% | 18 |
| 7B | Direct | 3 | 15 | 6, 3, 6 | 0.2800 | 100.00% | 3 |
| 7B | Flat | 2 | 18 | 6, 6, 6 | 0.0271 | 99.98% | 1 |
| 7B | **Scripted** | **3** | **18** | **6, 6, 6** | 0.0494 | 99.95% | 5 |
| 7B | Word | 3 | 13 | 6, 1, 6 | 0.5350 | 99.78% | 1 |
| 7B | **Brief** | **3** | **16** | **6, 4, 6** | 0.2581 | 99.98% | 2 |

Always guessing stable got 6/18 with a one-hot loss of 1.3333. Uniform probabilities score 0.6667 with expected random accuracy 6/18. The 7B flat prompt scored the best numerical loss but missed the named stable check. Direct missed the four-per-class minimum. The two bold formats met all four criteria. Neither was selected on an independent validation panel. The three demos changed both prompt length and content relative to direct. For 7B the flat and scripted prompts averaged 335 and 350 tokens. The same 18/18 after averaging hides a different susceptibility to option order.

![Per-case responses by model and format, with the true categories shown above each group](grid.svg)

### What the model wrote on its own

| Checkpoint | Request | Named correct / 3 | Numeric correct / 18 | Invalid first words / 18 | Final numeric / 18 |
|---|---|---:|---:|---:|---:|
| 0.5B | Word | 0 | 0 | 18 | 6 |
| 0.5B | Brief | 0 | 0 | 18 | 6 |
| 7B | Word | 2 | 13 | 0 | 13 |
| 7B | Brief | 2 | 16 | 0 | 16 |

For example, when asked to name the category for −0.40 nats, the small model answered “NLP” under Word. It sometimes appears to label the topic. Missing the required first word does not establish refusal. A later letter can be correct even when the initial output fails this rule. At 7B there were zero transitions from wrong to correct or correct to wrong on the numerical items within either live condition. Brief missed the two endpoints ±0.05. A generated justification could change the output through extra context, phrasing or anchoring. It cannot establish access to internal computation.

The weak small-model control limits our interpretation of AG-003 and AG-005. The ability to classify a supplied measurement is a prerequisite worth checking. It is neither a test of self-knowledge nor a guarantee that the model can infer an unknown effect. [AG-007](../AG-007/) asks the latter question.

## Reproduction and audit

Use the two revisions and timestamps in the raw records, the image `pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime`, one A100 80 GB, Python 3.11.13, float32, eager attention, TF32 off, seed 61006. The HF job executed an inline copy of the frozen runner with a 720-second timeout. Greedy generation used at most 40 tokens. The saved token arrays include padding. First answers precede label assignments. The final ballot always reads the immediate logits. No case was dropped.

```sh
python -m pip install transformers==5.5.4 huggingface-hub==1.10.1
STUDY_COMMIT=b3ca7132e8191ed637c0694ad6c4119aa8ec571d HF_HUB_DISABLE_PROGRESS_BARS=1 python -u scaling/positive.py > ag6.log
python research/score_positive.py ag6.log runs/ag6
python research/score_positive.py
python research/score_positive.py --export > ag6-ballots.jsonl
python research/test_positive.py
```

The importer verifies log chunks and digests and writes a new directory. The final three commands operate on the committed files. Raw float32 records store three letter logits followed by valid probability mass, in case then order sequence. Values in the scored case field represent hundredths of a nat, or an explicit category. The raw job used the AG5 log prefix for compatibility.

**Numerical note.** The original offline check stopped when the valid-letter softmax sum exceeded one. Twelve of the 630 7B ballots summed to 1.0000001192092896, one float32 step above one. The scorer now accepts exactly that much tolerance and caps only the mass diagnostic at one. The raw values and export are unchanged. No changes were made to letter logits, category losses, accuracy, thresholds or samples. No model rerun was required.

See [related work on first-token scoring, order, conversation and explanation](../references.md#prompts-decisions-and-evaluation-awareness). AI assisted with design, implementation, analysis and writing. No external registration.
