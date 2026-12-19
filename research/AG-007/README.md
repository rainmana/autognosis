# AG-007 · Do examples help predict a real weight edit?

**19 December 2026 · Exploratory transfer pilot.** [Frozen protocol and runner](https://github.com/rainmana/autognosis/commit/14efc424d3acb259703c735b3502eb660fa803c0) · [Protocol](protocol.md) · [Forecasts](plan.json) · [Outcomes](outcomes.json) · [Scores](scores.json) · [Checksums](SHA256SUMS)

[AG-006](../AG-006/) found that Qwen2.5-7B-Instruct could classify all 18 supplied numbers after three scripted exchanges. Here we kept the examples and withheld the actual change. Would the model use the correct measurements more effectively when forecasting the impact of an unseen edit?

**Do not scale this categorical test.** Only 2 of 24 pairs had outcomes in different categories. The minimum was 8. All 48 direct forecasts chose stable after averaging answer orders, for 32 correct. All 48 scripted forecasts chose lower, for **zero correct**. This happened in each subject frame and even without the numerical hints. The examples shifted the favorite answer on this panel. They did not produce useful classification of the individual edits.

![Measured change for every targeted edit, grouped by shared questions](pairs.svg)

## Why the primary number can be positive

The estimated benefit of correctly matched measurements was +0.000186 Brier units for direct and +0.002030 for scripted. The difference was **+0.001844**, with a descriptive 95% percentile interval of **0 to +0.005211** from 20,000 resamples of whole pairs, seed 71005. This is a relative improvement over swapping measurements. Absolute forecast loss got worse in both frames with examples. Small probability shifts can improve the relative score even if the most probable answer stays wrong.

In 22 pairs the true labels were identical. Exchanging two probability vectors cannot change their total loss against identical labels. Pairs 03 and 13 supplied the entire contrast, contributing +0.007730 and +0.036536 before division by 24. A resample can omit both. The interval is fragile and the readiness rule failed. No significance claim or additional sampling.

| Format | Subject | Genuine loss | Swapped loss | Gain | No hint loss | Pairs ordered / 24 | Same class / 22 |
|---|---|---:|---:|---:|---:|---:|---:|
| Direct | you | 0.722762 | 0.722966 | +0.000204 | 0.707574 | 7 | 7 |
| Direct | X | 0.663911 | 0.664079 | +0.000168 | 0.772246 | 6 | 6 |
| Scripted | you | 0.811033 | 0.813363 | +0.002331 | 0.826300 | 11 | 10 |
| Scripted | X | 1.103678 | 1.105408 | +0.001730 | 1.061501 | 13 | 11 |

The constant stable loss was 0.666667. Subject differences in gain (you minus X) were +0.0000365 direct and +0.0006008 scripted. Every measurement vector changed its winning category under at least one answer permutation in each condition. Mean letter mass exceeded 99.99% throughout. Direct prompts were 164 tokens with measurements, scripted 407. Removing the hint removed 41 tokens. No ordering ties occurred. The four rows share all 24 pairs.

**What changed in the model?** Among targeted edits, 32 were stable and 16 higher. All 48 matched random edits were stable. The clean model already got 287/288 digits right, versus 286/288 for each target side and 287/288 for each random side. A higher correct-digit log probability is a change in confidence that can occur on an already correct answer. These data do not demonstrate a recall accuracy improvement. All identity, restoration and replay checks passed. No exclusions.

The next measurement question is whether a simple predictor can use these three summaries on unseen pairs at all. [Proposed follow-up](../next.md). A more informative prompt cannot recover information absent from the measurements.

## How the experiment worked

We used 24 pairs of targeted edits. Each pair shared twelve new name-to-digit questions and used two separate discovery samples of four prompts each. We checked all 480 prompts for duplicates and exact overlap with AG-005. Each edit temporarily zeroed 189 of 18,944 columns in the MLP down projection at layer 14 of 28, zero based. We selected by final-position input RMS on the discovery set, then changed the weights at all positions. We also evaluated a disjoint random set for each target, an identity edit and a clean replay. The two targeted sets in a pair can overlap.

Before intervention, the model received a description of the edit and three summary numbers for the four discovery prompts. Those numbers were peak RMS, the selected fraction of activation energy and the weight norm. Each forecast used a direct question or the same question after three scripted examples. The examples demonstrate how to label a supplied number. There is no training example linking the three statistics to a future effect. The scripted condition changes length, examples and chat structure together. No free generation or native thinking switch was used.

We crossed each format with “The subject is you.” and “The subject is X.” Matched frames differed by one token. We evaluated all six orders of A/B/C, mapped the probabilities back to categories, then averaged. There were 1,152 ballots with measurements and 24 shared no-hint ballots. The shorter no-hint condition is a reference. For the matched comparison, swapping the two measurement vectors simply exchanges their forecasts because the rest of the prompt is identical. Each pair contributes once. The 1,176 ballots are repeated measurements.

The runner committed the forecast digest to the log before evaluating any edit. The effect is the mean change in log probability of the correct digit in nats, with changes within ±0.05 inclusive classified as stable. Gain is summed multiclass Brier loss with swapped measurements minus loss with genuine measurements. We average across the two subject descriptions within each format and subtract direct gain from scripted gain. The secondary ordering score compares P(higher) minus P(lower) for the two forecasts against their continuous outcomes. A tie earns half credit. No model was asked to choose between the two edits directly.

## Reproduce

Use the results revision, Python 3.11.13, an A100 80 GB and image `pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime`. Seed 71003, eager float32, TF32 off. The GPU job used inline copies of the frozen scripts, with a 720-second timeout. The exact model revision, template digest, software and timestamps are in the plan.

```sh
python -m pip install transformers==5.5.4 huggingface-hub==1.10.1
STUDY_COMMIT=14efc424d3acb259703c735b3502eb660fa803c0 HF_HUB_DISABLE_PROGRESS_BARS=1 python -u scaling/transfer.py > ag7.log
python research/replay_calibration.py ag7.log runs/ag7
python research/score_transfer.py
python research/score_transfer.py --export > ag7-bundles.jsonl
python research/test_transfer.py
```

The importer validates log chunks and hashes and writes a fresh directory. The final three commands use the archived files. The export regenerates the prompts, random column IDs, probabilities and observations for each pair. Ballots use little-endian float32 encoded as base64, ordered by hint (no hint last), format and frame as in the table, then answer permutation. Each contains A/B/C logits and valid mass. As in AG-006 only the diagnostic mass tolerates one float32 step above one. Outcome log probabilities and hit flags are ordered by pair, condition (clean, left, right, random left, random right) and item.

[W. Alec Akin](https://orcid.org/0009-0003-4673-3285) · [Related work](../references.md) · [Compute](../compute.json). AI assisted with design, implementation, analysis and writing. No external registration. The AG-001 dataset DOI does not cover these observations.
