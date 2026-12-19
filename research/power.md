# How many more trials?

**2026-12-19 · Planning note for OQ-01.** The unit for a self-reference interaction is the entire bundle. Each bundle contains two edits evaluated on one set of held-out questions, all permutations, both labels for the subject and both wordings. Compute the swapped-minus-genuine Brier benefit for each frame. Subtract the anonymous benefit from the self benefit, then average across wordings. Repeating a ballot, a process or an identical set of data adds zero independent bundles.

## Sensitivity, not a sample-size commitment

For one two-sided paired t test at alpha 0.05, the following are minimum counts under an independent normal model of bundle differences. The standardized effect is the absolute mean interaction divided by its *between-bundle* SD. The calculation uses a noncentral t distribution with n − 1 degrees of freedom and noncentrality d × √n. See [paired test parameters](https://www.statsmodels.org/stable/generated/statsmodels.stats.power.TTestPower.solve_power.html) and run [power.py](power.py) with SciPy 1.17.0.

| Standardized effect | 80% power | 90% power |
|---:|---:|---:|
| 0.50 | 34 | 44 |
| 0.30 | 90 | 119 |
| 0.20 | 199 | 265 |
| 0.10 | 787 | 1,053 |

At d = 0.20, 265 bundles mean 530 edits and 3,180 shared evaluation prompts under the AG-005 design. A second independent study of the same size would double that. Power is the chance of detecting the specified effect under the assumptions. It is not a probability that the hypothesis is true. Greater precision on one checkpoint cannot establish a general effect of training.

## Why we stopped at calibration

The [AG-005 pilot](AG-005/) had 33 exact structural zeros out of 48 interactions and a sample SD of 0.000300. The absolute mean divided by that SD was about 0.062. Plugging that unstable number into the normal model yields 2,746 bundles at 90% power. **Do not use this as a purchase order.** The observed average absolute movement was only 0.000142, far below the provisional 0.005 Brier interaction we wanted to detect. That target is a design choice. On this instrument it may be unattainable. A very small p-value for a tiny effect would not fix that limitation.

## Next design decisions

1. Test the interface on a positive control where a supplied quantity predicts the outcome by construction. Use a content-matched incorrect vector and verify the model can distinguish it. Evaluate a continuous forecast or a direct paired ranking so that two effects on the same side of an arbitrary cutoff remain distinguishable. Include both presentation orders and a neutral non-self task. Keep numerical telemetry and question complexity matched.
2. Calibrate that revised endpoint with fresh prompts. Choose a minimum useful effect in its own units and define whether the goal is detection, precision or equivalence. For equivalence, require the entire prespecified interval inside the practical band. Failure to reject zero cannot establish that.
3. Before confirmation, simulate the planned analysis with the observed dependence, ties, failures, variance uncertainty and plausible effect sizes. Check false-positive rates under a true null. Freeze one primary question, a single comparison, the number of bundles, seeds, thresholds, exclusions and a stopping rule before collecting outcomes. Use separate, immutable data for confirmation and replication. Account for multiplicity if claiming results across several checkpoints or endpoints.
4. Repeat on a second disjoint sample and, separately, another model lineage. To study post-training, compare matched stages on identical inputs and use a within-bundle difference of interactions. Power that contrast separately. Do not infer an RL effect from one base/instruct comparison. For conclusions about training randomness, the independent units need to include independently trained checkpoints or runs.

## AG-008 · How many independent comparisons?

We switched from three classes to asking which of two edits scores higher on the same inputs. This is a **different question** from the earlier self-versus-anonymous interaction. AG-008 tests an external linear predictor on a fixed model and generator. Its sample size cannot be reused as the power calculation for a difference between two prompts or two models.

The [locked protocol](AG-008/protocol.md) uses a one-sided exact test against 50% in each of two independent samples. We picked **320 pairs per sample** for about 94% joint power at 60% accuracy. Requiring both samples to pass is deliberately stringent. A sensitive test for a smaller difference costs more.

| True accuracy to design for | Example pairs per sample | Required wins per sample | Power to pass twice |
|---:|---:|---:|---:|
| 55% | 1,088 | 572 | 90.11% |
| 57.5% | 496 | 267 | 91.19% |
| 60% | 288 | 159 | 91.52% |
| 65% | 128 | 74 | 92.64% |

These illustrative alternatives were calculated after launch. Each is the first multiple of 16 reaching at least 90% joint power in the search in [rank_power.py](rank_power.py) using SciPy 1.17.0. Exact binomial thresholds change in steps, which makes power locally nonmonotone. Check the precise proposed sample size. The table assumes independent pairs and samples conditional on a fixed predictor and benchmark. It is a planning aid for **new** studies. No extra pairs are added to AG-008 to reach a desired outcome.

When two methods see the same examples, compare predictions within pairs. For binary success, plan the paired test around how often one method alone succeeds. For probability scores, plan around the distribution of the within-pair loss difference. For a model-family claim, sampling additional examples on one checkpoint does not address variation between checkpoints. Plan that level separately. Preserve the distinction between power, a scientifically useful improvement and independent replication.
