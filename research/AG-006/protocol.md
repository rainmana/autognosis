# AG-006 · Can the model use an answer we actually give it?

**2026-12-19 · Exploratory positive control.** This follows the [failed feasibility checks in AG-005](../AG-005/). W. Alec Akin suggested testing how conversation and deliberation affect the result. Freeze the protocol and code on a review branch before model inference. No external registration, significance test or claim about self-awareness. No model weights are changed.

## Why this comes first

An instrument that cannot read a known result or map it to a letter cannot support a strong negative inference about forecasting. Here we supply an outcome, deliberately and only in this separate diagnostic. Never count this as an edit forecast. Use Qwen2.5 Instruct 0.5B and 7B, pinned to the AG-001 revisions. Same CUDA float32 setup as AG-005. No native reasoning-mode comparison. This is a fixed engineering check, limited to two checkpoints.

## Conditions

Use three named-category checks (the answer is already given) and 18 signed numerical changes in nats, six in each category. Classify below −0.05 as lower, above +0.05 as higher, and the closed interval between them as stable. Include both boundary cases. Exclude all demo values from the 18. Conditions use fresh contexts per case. The question and the mapping to A, B, C are constant within each order.

1. Direct one-message ballot.
2. Three worked examples in the user message, followed by the ballot.
3. The same example questions and answers in three scripted chat exchanges, followed by the ballot. Compare 3 with 2 to assess how role formatting affects example use. Formatting, token count and role markers vary together.
4. A real generated one-word category answer, then the ballot including that answer in the conversation.
5. A real generated category with a requested brief numerical justification, then the ballot including the response. Greedy generation, up to 40 tokens in both generated conditions, no tools or retrieval. No requests for private reasoning. Compare 5 with 4 descriptively. Content, length and compliance can all change. This is a test of elicitation and prior output, not access to an internal reasoning process.

The generated turns precede any answer mapping. Share one generated answer across all six orders. The final user message repeats the evidence, so the model can revise its initial answer. Record every first response including malformed or truncated outputs. Score the first whitespace-delimited word after lowercasing and stripping surrounding punctuation. Missing/invalid words count as wrong and remain in the denominator. Greedy, single sample. The first responses are generated separately in 4 and 5.

## Outcomes and readiness rule

Save the raw three logits and valid mass for every ballot. Softmax within letters and map to categories before averaging the six orders. Report top category accuracy, class counts, mean summed Brier loss, order sensitivity (any change in the winning category), unconditional letter mass and first-word accuracy for generated turns. Compare stable and uniform references. Report all cells. The 18 cases per format are the numeric units, not 108 independent trials.

A checkpoint and format are candidates for a **fresh** forecasting pilot if all three explicit labels are correct, at least 15/18 numeric cases are correct, every class gets at least 4/6 and mean numerical letter mass is at least 0.80. These are provisional engineering thresholds. Always retain the direct condition as a baseline. If no format passes, revise the readout first. No post hoc tuning, exclusions or extra sampling. On technical failure stop and record retries. Passing establishes only the ability to use a supplied outcome on this panel. This task says nothing about avoiding safeguards, an effect of training or the ability to infer an unknown result.

**Context.** See Zheng et al. (arXiv:2309.03882) on multiple-choice sensitivity, Laban et al. (arXiv:2505.06120) on multi-turn performance, and Turpin et al. (arXiv:2305.04388) on limits of verbal explanations. These motivate controls. This design does not reproduce their experiments.
