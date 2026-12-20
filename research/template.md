# AG-___ · Research question

**Date and status** — planned, exploratory, confirmatory, failed, corrected or replicated. Link prior work and any registration. Record who chose the design and what data had already been seen.

**Attribution** — Record contributors, roles and supplied ORCID iDs. Project contact is [W. Alec Akin](https://orcid.org/0009-0003-4673-3285). Confirm authorship for each publication separately.

## Before looking at outcomes

- Claim, falsifier, primary endpoint, direction, unit of analysis, comparator and smallest effect of interest
- Sampling frame, planned independent units, sample-size rationale, seeds, stopping rules, treatment assignment, exclusions and handling of failed runs
- Discovery, calibration and evaluation partitions, including deduplication and contamination checks
- Information visible to the predictor, frozen prompts, scoring, randomization and forecast commit
- Prespecified uncertainty, multiple comparisons, sensitivity checks and replication rule

### Model coverage from AG-014 onward

- Freeze a copy of the [default panel](panel.json) with Marin-32B-Base in each inference study. Follow the [coverage checks](methodology.md#standing-comparison-with-marin).
- State the primary comparison and the separate Marin comparison, shared items, interface controls, response threshold, precision differences and budget.
- Report Marin's assigned and usable cases, missingness, effect, uncertainty, archive and any failures. For offline analysis only, identify the source records.

### Measurement review

Commit [all seven measurement fields](methodology.md) in this study’s `measurement.json` before inference. Copy the [example](AG-010/measurement.json) and replace every value. Run `python research/method_check.py`. Review what evidence could challenge the distinctions used in the question itself.

### Power and decision record

For a calibration pilot, state the specific feasibility question and the rule for proceeding. For a confirmatory comparison, fill in this table and commit the runnable analysis before testing. Use [power planning](power.md) to choose the calculation appropriate to the endpoint.

| Decision | Record before inference |
|---|---|
| Target | Minimum useful effect in natural units and why it matters |
| Sample | Independent units per sample, observations nested within them, and another sample for replication |
| Error rates | Sidedness, alpha, correction across planned claims, rejection boundary, tie handling |
| Sensitivity | Power at the target and at a smaller effect, null rejection rate, dependence assumptions and code |
| Precision | Interval construction, what varies and what stays fixed |
| Stop | Maximum sample, failure policy, cost limit, and any valid planned interim boundaries |
| Interpretation | Rules for support, replication, inconclusive evidence and practically small effects |

Keep new exploratory questions out of the confirmatory decision. If the budget cannot resolve the effect, label the study as a pilot or postpone it. Do not repeatedly add cases until the result crosses a cutoff. If uncertainty covers meaningful gains, say so even when the test fails.

## Execution

- Protocol and implementation commit, UTC start and end, model IDs, revisions, tokenizer and chat template hashes, licenses
- Environment lock or image digest, device, kernels, precision, determinism, runtime and cost
- Commands, intervention recipe, control selection, sham and rollback checks, failures and deviations
- Stable links and hashes for inputs, pre-edit ballots, per-item outcomes and derived tables

## Interpretation

Revisit the measurement record. Which conclusions survived changes in presentation or scoring? Which alternatives remain, and which distinctions or methods need revision? Link retained raw evidence and record any changes prospectively.

Report denominators, missingness, paired estimates, uncertainty, effect distributions and error cases. Separate exploratory follow-ups, null findings and alternative explanations. Note what would change the conclusion. Credit contributors and AI assistance. Record amendments as dated additions and link the corresponding article PR.
