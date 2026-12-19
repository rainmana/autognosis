# Draft · Can a checkpoint use measurements specific to this edit?

**No confirmatory run has started.** [AG-003](AG-003/) is a small exploratory interface pilot with a single dose and wording pair. Freeze the exact protocol, code, decision threshold, sample size and data splits before collecting new outcomes.

## Next after AG-009

**First isolate what moved.** Compare a fixed target location with permuted distractors against a moved target with a balanced schedule of distractors. Enumerate all 24 orders on a small calibration panel. Assign distinct digit permutations to discovery, practice and evaluation, and include a new-name split. Keep the intervention fixed across orders. Estimate item noise with more questions per pair before defining a meaningful reversal margin. Lock one comparison and fresh samples after calibration.

**Improve the response measure.** Require a successful output-format and known-answer check with free responses before a larger forecast run. Separate A/B letter mass, the choice conditional on two letters, an explicit probability report and the final answer after full generation. Keep abstention and malformed outputs. Compare practice copying on the same examples. Design a case in which losing the margin matters, such as choosing which of two uncertain decisions deserves the last inspection. Include an irrelevant reminder, full information, and a targeted repair in separate contexts. See [the methods and question bank](context-methods.md).

## Earlier plan after AG-008

The locked three-feature predictor missed the decision rule twice. The two 12-question halves agreed on the measured winner in 90.6% and 89.1% of pairs. Use that observation as a design lead. The agreement is a secondary analysis on the same pairs.

On new pairs, compare the existing summaries with an actual temporary edit on a separate practice panel. Keep practice and evaluation disjoint. Compare new digit assignments for the same names and a second task with different names to measure generalization. Keep the actual evaluation outcomes hidden until forecasts are frozen. Include an intervention-cost budget and an independent baseline that simply uses the practice winner. If that baseline works, require any claim about a model's ability to use the data to compare it against this rule, genuine versus swapped evidence and a separate observer. Power the **paired improvement** on calibration data. Do not reuse the 320-pair calculation for that contrast.

## Earlier plan after AG-006 and AG-007

The [known-answer control](AG-006/) worked on 7B. The [transfer pilot](AG-007/) failed the categorical readiness rule. Preserve these failures. Do not change the threshold, regroup pairs or expand this pilot to chase significance.

First check whether the measurements contain usable information. Fit a simple predictor of within-pair continuous differences from the three summary differences on development pairs only. Use pairwise subtraction to remove shared question difficulty, fit training-only scaling and a linear model without an intercept, and reserve new pairs for a frozen evaluation. Include a constant tie, single-feature rules and within-pair shuffled inputs. Confirm the ordering on a second disjoint question panel to estimate its repeatability. If the underlying ordering is unstable, increase questions per pair during calibration. If this predictor fails, compare richer discovery-only signals including the change from a temporary edit on separate practice items. A weak baseline cannot prove that no information is present.

Then ask the model directly which of two edits will have the greater effect. Reverse their order, counterbalance answer tokens, allow abstention in a separate arm and record generated text. Check known pairs first. Compare the same evidence in live, scripted and flattened conversations under [OQ-02](open-questions.md). Keep the model, task and budget matched. Test self-specific prediction against another observer. Hold evaluation notices and simulated feedback until replication. Freeze a new protocol and power the paired contrast before confirmation.

## Earlier December 19 update

[AG-005](AG-005/) failed the prespecified feasibility checks for scaling this categorical interface. See [power planning](power.md) before designing a confirmation. A new positive control and paired ranking test come first. For the separate column experiment in [AG-004](AG-004/), compare the observed 19-versus-19 split with a distribution of random reassignments of the same 38 columns on a new panel. Keep the shared 30 fixed. Also include activity-matched alternatives from outside the original sets. The old proposal follows for context.

## First comparison

Use a single pinned checkpoint, one forecasting template and a fixed intervention grid. For each edit compare the same model seeing accurate discovery statistics versus a plausible mismatched vector. Keep the no-statistics prompt as a secondary reference. Randomly derange the vector across independently sampled blocks matched on task, depth, edit size, multiplier and formatted token count. Reject identical rounded vectors and report collision rates. Keep the vector intact. Fix the donor mapping and validate token counts before observing outcomes.

Use disjoint discovery, dose-calibration and test prompts, with dataset-wide checks for duplicates and prior pilot overlap. Choose doses on calibration data to avoid an almost constant outcome. Lock the doses for the test set. Reuse all six label permutations in every arm. Save the raw logits, label maps, conditional probabilities, probability mass outside the choices and code revision before applying any test edit. Never pass downstream shifts on evaluation items into a forecast.

## Related open question

[OQ-01](open-questions.md) proposes repeating these same forecasts with the subject identified as the model itself or by an anonymous ID. Pilot the wording before comparing training stages. Keep the framing interaction separate from the primary measurement contrast.

## Analysis

Primary per-edit contrast = Brier loss with mismatched data minus Brier loss with true data, after averaging category probabilities across permutations. Positive values favor accurate measurements. Use independently generated bundles as replication units. Keep donor permutations, repeated doses and shared examples within bundles. Determine bundle count and a fixed stopping rule using a separate calibration simulation. Specify an interval and smallest meaningful effect before testing. Report every assigned bundle, uncertainty, class counts and exclusions. Compare against a constant stable rule and calibration-set frequencies. Show per-item distributions alongside means.

An accurate-vector advantage could reflect generic numerical reasoning. Next, cross two checkpoints as subject and observer in both directions on the same records. Test whether matching the observer to the subject adds predictive value after controlling for subject and observer. Keep architecture and difficulty in view. In a separate behavioral experiment, randomize whether prior written reflections are included and measure whether the next choice tests a new layer or multiplier. Do not combine that endpoint with forecast accuracy.

## Which tools earn a place?

1. [NNsight](https://nnsight.net/) is optional for post-edit tracing and position masks. [nnterp](https://github.com/ndif-team/nnterp) can standardize component access. Check module support and numerical parity on each architecture, especially the hybrid 27B. The local replay validates only one model. Check [NDIF availability and revision](https://nnsight.net/ndif/models/) before considering remote execution.
2. Use [pyvene](https://github.com/stanfordnlp/pyvene) or a second NNsight implementation to patch a downstream component on a clean/edited pair. Include same-state and mismatched-source patches. Measure absolute recovery and record the full effect before dividing by it. A nearly zero denominator makes recovery ratios misleading. See [Zhang and Nanda](https://arxiv.org/abs/2309.16042).
3. [Baukit](https://github.com/davidbau/baukit) is an alternative if scoped hooks and streaming statistics are sufficient. Profile overhead before adding a second tracing framework.
4. Try [SAELens](https://github.com/decoderesearch/SAELens) only with a matching checkpoint, normalization and hook. Measure reconstruction error and held-out selectivity. [Neuronpedia explanations](https://docs.neuronpedia.org/sparse-autoencoders/auto-interp) can be generated by models. Treat them as candidate labels. A residual feature has no guaranteed one-to-one mapping to a weight column. Compare true versus shuffled descriptions using discovery data only.
