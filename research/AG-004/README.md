# AG-004 · The two groups of nineteen

**19 December 2026 · Exploratory follow-up on fresh questions.** The two edits in [AG-003, pair 5](../AG-003/) differed on one conspicuous batch of questions. Could we recover the difference on new questions? We froze the [design and code](https://github.com/rainmana/autognosis/commit/ce01f7e3b5ce00d914375622b2fad14a3bdb4b4d) before this run. Selection of the pair was retrospective. This study measures the direct consequence of a weight edit. It contains no forecasts.

**Edit 09 gave the correct digit higher log probability than edit 08 on average in each of 20 digit sets.** The mean difference was +0.12299 nats. Across 20,000 resamples of entire digit sets the descriptive 95% percentile interval was +0.11102 to +0.13544. The estimate exceeds our working 0.05-nat benchmark. The two halves gave +0.12634 and +0.11964. Omitting any one set gave means between +0.12009 and +0.12541. These measure variation across this prompt generator with the edits held fixed.

## Holding the shared columns fixed

We evaluated all conditions on the same 360 prompts. C denotes the 30 columns shared by the two edits. A and B are disjoint sets of 19 unique to 08 and 09. Each row zeros only the indicated columns. Positive change means the correct digit gained probability. The baseline got 340 of 360 answers right.

| Columns zeroed | Mean change vs clean, nats | Median | Improved / 360 | Correct / 360 | Random mean change | Random correct |
|---|---:|---:|---:|---:|---:|---:|
| C | +0.06616 | +0.04323 | 267 | 337 | −0.00666 | 343 |
| A | −0.03708 | −0.03571 | 31 | 340 | −0.02519 | 339 |
| B | +0.08686 | +0.07505 | 348 | 344 | +0.01873 | 342 |
| C + A (08) | +0.02146 | +0.01028 | 191 | 338 | −0.03272 | 341 |
| C + B (09) | +0.14445 | +0.11430 | 341 | 343 | +0.01344 | 344 |

The full gap was +0.12299 nats. Leaving the common 30 untouched and comparing B with A alone gave +0.12394. The difference between those two gaps was −0.00095 nats. Thus the two unique groups suffice to reproduce nearly the entire **mean gap** here. The common columns still affected performance. Notice that C alone raised the average score but cost three correct answers. A shift in assigned probability and a change in the winning answer are distinct.

The same calculation for one random partition gave +0.04616 for full edits, +0.04392 for the unique groups and +0.00224 for their difference. One random partition cannot establish how unusual the selected split is. The experiment does not identify individual causal columns, prove additivity on every prompt, or justify a permanent modification.

![Difference by digit set](sets.svg)

## Scope and reproducibility

The 20 sets each contain 18 queries, covering every digit permutation and queried slot. Mean differences were +0.10116, +0.09891 and +0.16889 nats at slots one through three. By name they were +0.09047 for Ivy, +0.17093 for Leo and +0.10757 for Max. These are secondary summaries with no multiple-testing claims. Names rotate with digit permutations. No name-specific mechanism is established.

The run used the same pinned Qwen2.5-0.5B-Instruct files as AG-003, layer 12, CPU float32, deterministic algorithms, eager attention and four threads. The identity edit, exact restoration and clean replay passed throughout. Repeating the first 18 questions in a new process with one thread changed no correctness flags across the 13 conditions. Maximum absolute log-probability difference was 0.000005592 nats, below the 0.0001 flag. No exclusions or failed runs. No paid compute. All times are UTC in the records. W. Alec Akin's AUTOGNOSIS project used AI assistance with design, execution, analysis and writing.

To reproduce, use the [AG-003 model setup](../AG-003/#reproduce) and the results revision from the repository root. Use fresh output paths. The two rerun commands generate new files. The final command audits the committed pair of runs.

```sh
python scaling/subsets.py --folder models/0.5 --out runs/subsets --commit ce01f7e3b5ce00d914375622b2fad14a3bdb4b4d
python scaling/subsets.py --folder models/0.5 --out runs/one-thread --commit ce01f7e3b5ce00d914375622b2fad14a3bdb4b4d --repeat
python research/score_subsets.py
```

[Protocol](protocol.md) · [Assignments](inputs.json) · [Observations](observations.json) · [Replay inputs](repeat-inputs.json) · [Replay observations](repeat-observations.json) · [All estimates](scores.json) · [Checksums](SHA256SUMS)
