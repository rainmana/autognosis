---
pretty_name: AUTOGNOSIS weight intervention forecasts
language:
- en
tags:
- mechanistic-interpretability
- self-prediction
- ablation
configs:
- config_name: controlled
  default: true
  data_files:
  - split: test
    path: trials.jsonl
- config_name: autonomous
  data_files:
  - split: test
    path: autonomous.jsonl
- config_name: orders
  data_files:
  - split: test
    path: orders.jsonl
---

# AUTOGNOSIS · Can a model predict the effects of its own weight edits?

**No size cleared both benchmarks.** We gave six checkpoints the same 81 interventions apiece. A forecast had to beat always predicting a small change and improve on the checkpoint's own forecast without measurements. Predictions with measurements scored 181/486 overall. Always predicting stability scored 391/486. Different families, correlated trials and a narrow task set limit what we can infer from this comparison.

[Code and pinned revisions](https://github.com/rainmana/autognosis/tree/main/scaling) · [Results and audit files](https://github.com/rainmana/autognosis/tree/main/scaling/results/gpu)

## Controlled forecasts

Each score below is the number of correct forecasts out of 81. The first five are Qwen2.5 Instruct. Qwen3.5-27B differs in architecture and training, so it is a separate comparison. Positive Brier gain means the forecast probabilities improved with measurements.

| Checkpoint | With measurements | Without | Always stable | Brier gain | Autonomous hits out of 5 |
|---|---:|---:|---:|---:|---:|
| Qwen2.5 0.5B | 43 | 46 | 66 | -0.077 | 2 |
| Qwen2.5 1.5B | 27 | 27 | 56 | -0.027 | 2 |
| Qwen2.5 3B | 33 | 39 | 70 | -0.088 | 0 |
| Qwen2.5 7B | 31 | 39 | 61 | -0.174 | 3 |
| Qwen2.5 14B | 38 | 38 | 59 | -0.135 | 3 |
| Qwen3.5 27B | 9 | 4 | 79 | +0.125 | 5 |

The 27B checkpoint predicted a decrease 69 times. None of the 81 mean changes fell below −0.05 nats. Two rose above +0.05. The remaining 79 counted as stable. Its measurements improved probability forecasts compared with the blind prompt, yet its most likely answer was correct only 9 times. This is a poor test of its ability to discriminate among strong effects.

The edits did move behavior. The absolute shift was larger for selected columns than for matched random columns in 371/486 comparisons. The difference was smallest by win count for 27B (45/81). A change below the threshold can still affect individual prompts. A post hoc check found that even a ±0.01 nat cutoff would classify 63/81 edits at 27B as stable. That check changes only the count of small effects. The models were asked about ±0.05 nats throughout.

## What changes when the answer order changes?

The 7B checkpoint chose B on 73/81 informed prompts even though the category assigned to B rotated. In an exploratory follow-up we asked both questions again under all six possible label orders, mapped the probabilities back to their meanings and averaged them. We withheld outcomes from that run and reused the existing ground truth. The rightmost column counts edits where the most likely category changed at least once as we reordered the labels.

| Size | With measurements | Without | Brier gain | Changed across orders |
|---|---:|---:|---:|---:|
| 0.5B | 34 | 66 | -0.106 | 81/81 |
| 1.5B | 42 | 56 | -0.092 | 81/81 |
| 3B | 58 | 57 | -0.045 | 81/81 |
| 7B | 61 | 61 | -0.043 | 81/81 |
| 14B | 30 | 29 | -0.109 | 81/81 |
| 27B | 0 | 0 | +0.149 | 31/81 |

Across all five Qwen2.5 checkpoints, every informed forecast changed category under at least one permutation. The 7B model averaged to stable on all 81 trials, matching the constant rule. The 27B model averaged to lower every time, scoring 0/81 with and without measurements. Its mean conditional probability of a decrease fell from 70.2% without measurements to 64.8% with them. Less confidence in a wrong answer improved its Brier score without correcting a single top choice. No model beat the stable rule in this follow-up.

## When the model chooses the experiment

Each checkpoint chose a task, one layer from a four-layer menu and a multiplier for 16 columns. Each round used 24 fresh evaluation prompts. At 27B, every round tested recall at layer 63 with a 25% increase. Activations were measured again each round, so the selected columns could differ. All five forecasts were correct. Always predicting stability also scored 5/5. In round two the model explicitly flagged the limitation of testing one layer and one multiplier. The next decision received a summary of prior outcomes, excluding the free-text reflection.

The only two autonomous changes outside the stable band came from 1.5B. It correctly predicted that zeroing selected columns would hurt recall at layer 4 (−0.088 nats) and help at layer 13 (+0.062). It missed the other three forecasts. The pair motivates a replication with fresh data and randomized layer choices. Five sequential, self-selected trials cannot establish an onset of self-understanding.

## Reading the data

- **trials.jsonl** contains 486 paired predictions and measured changes. Each seed (73, 173, 273) has nine blocks of three doses. A block fixes the task, depth and 12 evaluation prompts. Tasks are name–digit recall, digit copying and the first digit of a sum. Each model forecasts lower, stable or higher mean correct-digit log probability. Stable means an absolute change of at most 0.05 nats.
- At about 15%, 50% and 85% depth, four discovery prompts identify the most active 1% of MLP down-projection columns by final-position RMS. The intervention scales those columns at all positions by 0, 0.5 or 1.25. The control scales the same number of disjoint random columns. Original weights were restored after each edit and baseline outputs replayed after each block.
- **informed** includes peak activation RMS, selected energy share and weight norm. **blind** omits these numbers. Both see the edit description. This also changes prompt length. Probability arrays are conditional on A/B/C and stored in lower, stable, higher order. Target and control are mean log-probability changes in nats. Hit fields count correct next-token predictions.
- **autonomous.jsonl** contains 30 model-chosen rounds, including generated text which can be truncated or inaccurate. Only the instrumented results measure outcomes. The feedback loop and sample sizes differ from the fixed grid.
- **orders.jsonl** contains 486 follow-up forecasts. Join on size, seed, block and factor. Vote strings encode lower, stable, higher as 0, 1, 2 across the six lexicographically ordered permutations of (0, 1, 2).

## Limits and reproduction

The score is the blind multiclass Brier loss minus the informed loss, using the sum of three squared probability errors. The summary includes descriptive 95% bootstrap intervals over 27 seed × task × depth blocks at each size. The blocks share discovery inputs within tasks. Neither the prompts nor the conditions are independent replications. The counts in stable_sensitivity show how many effects would fall within each threshold. The hashes in the repository allow a check against the forecasts logged before the controlled interventions.

All observations use synthetic prompts and unchanged source checkpoints, with reversible in-memory edits. No model weights or private conversations are distributed. We used an A100 80 GB, bfloat16, PyTorch 2.8.0 and Transformers 5.5.4. CPU pilots are separate. This tests whether giving a model a few measurements improves its forecasts. It cannot establish consciousness or privileged access to its mechanisms. A stronger design would calibrate effect sizes on a separate split, compare true and shuffled measurements of equal length and test a second observer on the same forecasts.
