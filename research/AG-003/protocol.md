# AG-003 · Does the word “you” change how a model uses evidence?

**2026-12-19 · Exploratory interface pilot for [OQ-01](../open-questions.md).** Freeze this protocol and runner on GitHub before model inference. No formal registration or confirmatory decision. The study uses the checkpoint, task, depth and dose chosen after seeing AG-002. This is one wording pair and one instruction-tuned model. It cannot identify a training effect.

## Fixed design

- Use the AG-002 Qwen2.5-0.5B-Instruct snapshot on CPU in float32. Form six pairs of two discovery blocks, a small engineering budget to test the pipeline. Use all 12 blocks once, no optional stopping, filtering or tuning. No dose calibration. Stop on a failed check and document any retry.
- Seed 190326. Sample 192 distinct ordered triples of different digits without replacement. Use new names May, Leo and Sam so that no prompt matches the Amy/Ben/Cleo pilots. Each block has four discovery prompts and twelve separate evaluation prompts (four questions per name). No calibration or confirmatory reuse of these examples.
- Select 49 of 4,864 input channels at the zero-based layer 12 MLP down projection by RMS at the last position across four discovery prompts. Zero those weight columns at every token. Also test 49 random disjoint columns, identity edit, and clean replay. Require exact rollback and identical sham and replay logits.
- Two descriptions differ by one token, “The subject is you.” or “The subject is X.” The subject is always the same checkpoint. Give the true discovery vector (peak RMS, selected energy fraction, weight norm), the paired block's whole vector, or no vector. Match formatted lengths within and across pairs in the numerical conditions. Reject duplicate vectors. The no-vector reference is shorter.
- Run all six permutations of lower, stable, higher. Store letter logits, unconditional valid mass and conditional probabilities. Identical prompts share a single forward result, including the swapped donor and no-vector references. Average mapped probabilities over orders. Write the file and record its SHA-256 before edits.
- Actual class uses the mean change in log probability of the correct next digit in nats. Lower below −0.05, higher above +0.05, stable otherwise. Report per-item shifts, correct counts, class totals, random edits, constant stable benchmark, answer-order sensitivity and raw probability mass.

## Planned descriptive analysis

Use summed three-class Brier loss. Within each frame compute swapped minus true loss. Positive favors genuine measurements. Report the self benefit minus anonymous benefit. Negative would point in the direction suggested in OQ-01. A pair sharing the same outcome class has exactly zero paired benefit by construction. Show all six pairs, how many have distinct outcomes, and the range of leave-one-pair-out means. Also report mean total variation between true and swapped probabilities, and across the two frames for true evidence. These describe movement separately from accuracy.

The unit is a donor pair, never a ballot. No significance tests, confidence claims or minimum relevant effect in this feasibility run. A single wording contrast can reflect ordinary lexical effects. A forced letter cannot measure a refusal, awareness or a belief about access. Repeat with multiple wordings and calibrated doses before comparing training stages. Code and protocol prepared with AI assistance from W. Alec Akin's proposed question.
