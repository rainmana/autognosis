# AG-009 · When order changes the winner

19 December 2026 · [W. Alec Akin](https://orcid.org/0009-0003-4673-3285) · [Protocol](protocol.md) · [Pre-run commit](https://github.com/rainmana/autognosis/commit/acb1b71775f94a094be939e992b23366120dbdef) · [Scores](scores.json) · [Prompt methods and references](../context-methods.md)

**Exploratory pilot.** Reversing the order of four facts changed which edit scored higher in **12 of 64 pairs** (18.75%, descriptive 95% bootstrap interval 9.38–28.13%). All 768 matched questions kept their answers and exact token multisets. An edit could win by a tiny amount. The figure shows every margin.

![The 64 paired differences sorted by original gap](order.svg)

## Two different manipulations

Consider the final bundle's first evaluation question. Both versions ask for Bob, whose digit is 7.

```text
Facts: Ann = 2, Art = 3, Bob = 7, Pat = 4.
Bob =

Facts: Pat = 4, Bob = 7, Art = 3, Ann = 2.
Bob =
```

The runner preserves a space after the final equals sign. Every reversed prompt has eight changed token positions, the same number of tokens and the same unigram histogram as its partner. A bag of tokens cannot distinguish these versions. Reversal simultaneously moves the relevant fact and the distractors. It does not isolate position from all other ordering effects.

We also independently reversed the order of **two proposed edits in the forecast** and reassigned the A/B labels. Every comparison of two row orders with the same labels and evidence preserved the token multiset. The forecast was made before evaluating either order of the test questions. We reused those forecasts to check both outcomes. The forecaster was never told which fact order would be used.

## Evidence from the recall task

For each pair the harness selected two sets of 189 MLP columns at layer 14 from separate samples of four prompts. It tested them on the same 12 practice questions, then on 12 new questions and their reversals. The checkpoint and masks were held fixed across orders. Each score is mean log probability of the correct digit, in nats. The winning edit can be the less harmful of two edits. A win need not change the top digit.

The average absolute change in **clean** log probability under reversal was 0.2092 nats. For each edit we also computed edited minus clean on each version, then took the absolute difference between those effects. That averaged **0.0885 nats** (0.0806–0.0965). These two absolute magnitudes cannot be subtracted to estimate mediation. Separately, for each set of 12 we compared the two edits' mean scores to identify the winner. No ties occurred.

| Location of the requested assignment | Mean tokens following its digit | Clean log probability | Mean edited minus clean |
|---|---:|---:|---:|
| First | 19.19 | −0.318 | +0.0324 |
| Second | 14.28 | −0.442 | +0.0004 |
| Third | 9.28 | −0.274 | +0.0539 |
| Fourth | 4.19 | −0.213 | +0.0896 |

Each row summarizes 384 presentations including matched reversals. The 26-token and 27-token prompts averaged +0.0460 and +0.0379 nats respectively. The longer queries have different names. That association cannot be attributed to length alone.

**Retrospective context.** In the two [AG-008 archives](archive.json), the mean effect by assignment position was (+0.0159, +0.0396, +0.0363, +0.0537) and (+0.0175, +0.0407, +0.0342, +0.0549) nats. Each cell had 1,920 questions. Those comparisons mixed different questions. AG-009 adds a “Facts” prefix to preserve the token multiset under reversal and uses a new seed. It does not replicate the exact earlier wording or slot profile.

## What the forecaster saw

Each independent context contains the peak activation RMS, selected energy share and weight norm for both edits. The original unedited Qwen2.5-7B-Instruct checkpoint received one user message. Four conditions disclose different amounts of the actual practice results. Each layout gives two possible next-token logits. We condition on those two letters, map back to the underlying edits, then average the four layouts per pair.

| Practice report | Input tokens | Original wins / 64 | Reversed wins / 64 | Brier loss (original) | Mean A+B mass | Row swaps flipping choice / 128 |
|---|---:|---:|---:|---:|---:|---:|
| Withheld | 161 | 29 | 27 | 0.2519 | 1.01% | 0 |
| Numerical changes only | 189 | 53 | 55 | 0.1852 | 0.32% | 42 |
| Winner only | 166 | 55 | 55 | 0.1306 | 50.10% | 0 |
| Numerical changes and winner | 194 | 55 | 55 | 0.1401 | 50.18% | 0 |
| Copy practice winner | — | 55 | 55 | — | — | — |

The full report corrected 33 previously incorrect choices and spoiled 7 correct choices relative to withholding results. Conditional accuracy increased by 40.63 percentage points (23.44–56.25). Both explicit-winner conditions picked the practice winner in 64/64 pairs. The numbers-only arm did so in 62/64. The practice rule already performs well. The conditions alter explicitness, content and length together. A correct conditional choice can reflect copying and does not demonstrate privileged access, metacognition or a successful live conversation.

### Supplemental greedy text audit

We saw the low letter mass first, then [froze this follow-up](https://github.com/rainmana/autognosis/commit/4533124525238d297507e9558f0513e35d037112). We replayed all 1,024 stored input sequences, generating at most 12 tokens each. The two original logits were reproduced exactly in all 1,024 cases. This replay adds no independent pairs.

| Report | Layouts | First token A/B | Starts with standalone A/B | Any A/B mention | Finished by 12 tokens | Correct strict starts / all layouts |
|---|---:|---:|---:|---:|---:|---:|
| Withheld | 256 | 0 | 0 | 0 | 0 | 0/256 |
| Numbers | 256 | 0 | 0 | 0 | 0 | 0/256 |
| Winner | 256 | 133 | 133 | 193 | 133 | 115/256 |
| Both | 256 | 143 | 143 | 255 | 143 | 124/256 |

Every numerical-only reply began “To determine which edit will score higher on 12 new”. All of them reached the token cap. The 42 flips in that arm concern conditional letter rankings. They do not show 42 changes of mind. The 0/256 strictly correct starts reflect formatting. Final accuracy is unknown for incomplete replies. A mention might simply restate the question. Among the 276 starts that did name a letter, all agreed with that layout's conditional choice. This selected subset cannot stand in for the remaining outputs. See [audit design](prefix-protocol.md), [results](prefix-scores.json) and [Wang et al.](https://arxiv.org/abs/2402.14499).

## Scope and reproduction

We used one model revision, one synthetic task, 64 independent source bundles and no external registration. All matched variants stayed together in 10,000 whole-bundle bootstrap resamples with seed 90120. Intervals are descriptive percentile ranges. No added pairs or exclusions. All sham, weight restoration, direct-edit parity, replay and token checks passed. This calibrates the instrument. It does not establish a general effect across model families.

The [main runner](../../scaling/context_probe.py) regenerates exact task and user strings. The [export](../score_context.py) contains serialized input token IDs, target offsets, surface counts, token-frequency entropy, repeated bigrams, scores, edits, evidence and per-layout choices. The tokenizer is fixed. The weight change affects log probabilities on unchanged token IDs. Text statistics refer to the user content while forecast token IDs include chat framing. A separate export contains the generated prefix and its measurements.

Use Python 3.12 for offline verification. Each compressed archive is zlib. The plan and result contain JSON. Columns are sorted little-endian uint16 values, pair then side. The plan includes the IDs for all prompts. The evaluation IDs are used only for constructing and checking the dataset. No evaluation outcome entered a forecast.

```sh
python research/verify.py
python research/test_context.py
python research/score_context.py --export > ag9-bundles.jsonl
python research/score_prefix.py --export > ag9-replies.jsonl
python research/score_context.py --meta
```

To rerun in a fresh checkout of this results revision, use an A100 80 GB with `pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime`, float32, eager attention and TF32 off. The two jobs used inline copies of the runners. The replay uses archived input IDs. The importer for the main job writes a fresh directory. The prefix importer requires a new output file.

```sh
python -m pip install transformers==5.5.4 huggingface-hub==1.10.1
export HF_HUB_DISABLE_PROGRESS_BARS=1
STUDY_COMMIT=acb1b71775f94a094be939e992b23366120dbdef python -u scaling/context_probe.py > ag9.log
python research/score_context.py --import ag9.log runs/ag9
STUDY_COMMIT=4533124525238d297507e9558f0513e35d037112 python -u scaling/context_replay.py > prefix.log
python research/score_prefix.py --import prefix.log runs/ag9/prefix.zlib
```

[Checksums](SHA256SUMS) · [Compute](../compute.json) · [Candidate follow-up probes](../metacognition.json). AI assisted design, execution, analysis and writing. Versioned separately from the AG-001 dataset DOI.
