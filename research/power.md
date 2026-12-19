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
