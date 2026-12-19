# AG-004 · Does the difference between edits 08 and 09 survive new questions?

**19 December 2026. Prospective protocol for an exploratory follow-up.** No external registration. Pair 5 was selected after seeing [AG-003](../AG-003/). Fix code and protocol in Git before collecting outcomes. This tests a mechanism in a particular checkpoint. It supplies no new self-reference forecasts.

## Question and estimand

Hold fixed the 30 layer-12 down-projection columns common to both edits (C), and the two disjoint sets of 19 unique columns (A from 08, B from 09). Every ablation zeros full weight columns at all positions and then restores them. Use one frozen Qwen2.5-0.5B-Instruct snapshot in float32, matching AG-003. The same questions go to each arm.

Primary descriptive contrast is mean correct-digit log probability under C+B minus C+A, in nats. Positive favors edit 09. Report the paired mean, a percentile interval from 20,000 bootstrap resamples of entire digit sets (seed 41004), all set means, leave-one-set-out range and the two fixed half-sample means. As a working practical threshold, 0.05 nats corresponds to about 5% relative change in geometric mean probability. Uncertainty describes variation across digit sets for these fixed edits and prompt generator only. No family-wide claims, hypothesis tests or optional stopping.

Secondary diagnostics are C, A, B and both full edits relative to clean, plus B minus A without the common set. Subtract that last contrast from the primary one to quantify nonadditivity on the log-probability scale. Report top-1 hits, per-item changes, and the same decomposition for a seeded size-matched random partition drawn without replacement outside the 68 columns. This single partition does not estimate a null distribution. Compare by name and by query position descriptively.

## Sampling and failure rules

Draw 20 unordered sets of three different digits without replacement from the 120 possibilities (seed 41003). A CPU feasibility budget fixes the sample size, not a power calculation. Each set yields all six permutations of the digits crossed with three target positions. Rotate the three names Ivy, Leo and Max cyclically across permutations, twice per rotation. Each name occurs twice at each target position per set. This balances name and position marginally. It does not fully cross name order and digit order. No exact prompt from AG-003 or the Amy/Ben/Cleo pilot is eligible. Digit combinations can recur across studies. Split the draw into the first ten sets and the last ten for a stability check. There are 360 prompts nested in 20 sets, one model and one selected pair.

Save inputs before editing. Retain every assigned item. Require finite logits, exact identity-edit and clean replay logits, and exact weight restoration for every arm. Stop and document a failed run. Repeat the first complete set in a separate process using one CPU thread instead of four. Report maximum absolute log-probability disagreement and changed top-1 correctness flags across arms. Flag differences above 0.0001 nats or any changed flags. Retain both records. This technical check is distinct from new data or independent model training.
