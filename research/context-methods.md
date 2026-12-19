# From prompt order to evidence use

19 December 2026 · W. Alec Akin · [AG-009](AG-009/) · [Ten original candidate probes](metacognition.json) · [Open questions](open-questions.md)

## Three different places an order effect can enter

1. **Discovery.** Changing the practice examples or their order may select different columns. Preserve both the ordered input and the selected set. Compare set overlap and effect sizes. A test of position alone should freeze the chosen intervention.
2. **Forecasting.** The investigator can favor the first row, the letter A or the last observation. Independently rotate the rows and reassign the letters. Remap probabilities before comparing decisions. Repeat the same model with reset contexts. A fixed prompt read twice measures technical repeatability.
3. **Evaluation.** The same intervention can have different effects depending on the question. Hold the mapping, target, name and digit fixed and reorder the evidence. Score clean and edited responses to each version. Subtract the clean score separately for each order before comparing the effects.

A weight change cannot retokenize a constant string under a frozen tokenizer. The input IDs stay fixed. The network's response to those IDs can change. When the assistant generates a reply, that reply and the following transcript really do become new input. Measure the actual serialized prefix again. Keep initial features, assigned conditions, generated intermediates and eventual outcomes in different fields. Putting post-answer features into a pre-answer prediction would leak the outcome.

### What to archive

| Unit | Variables and checks |
|---|---|
| Text and encoding | Exact string, UTF-8 bytes, template and tokenizer revisions, token IDs, lengths including role markers, padding and truncation policy |
| Lexical structure | Words, numbers, type counts, repetition, token-frequency entropy, punctuation and boundaries. Token diversity alone cannot encode who did what. |
| Evidence | Fact identity, source, role, slot, distance from the answer, values present or missing, superseded facts, which edit the values belong to |
| Conversation | Ordered turns, actual generated text and token counts, restatements of a goal, requests, corrections, revision point, response latency and verification cost |
| Outputs | Clean and edited log probabilities, admissible response mass, actual text, accuracy, abstention, selected action, calibration and costs |

AG-009 implements the first, second and third rows for its templated cases to the extent recorded in its [export](score_context.py). It records letter logits and recall scores. It does not collect a live conversation. Its word counts are regex-based. Its empirical unigram entropy is a property of the token histogram. It does not measure meaning, uncertainty about an answer, or MCW health.

## Where MCW makes a testable prediction

[MCW Constitution v1.1](https://github.com/rainmana/mcw-framework/blob/8365d220f2676f248c934e20f23e427e01cf3ce8/docs/constitution.md) limits the canonical construct to human–AI coordination. The framework's empirical claims remain L0–L1. [Experiments 2, 3 and 6](https://github.com/rainmana/mcw-framework/blob/8365d220f2676f248c934e20f23e427e01cf3ce8/docs/experiments/toy_experiments.md) are design sources. The following model-only analogues are proposals (L0), with **no amendment** to the framework or evidence for human–AI coupling. AG-009 is a designed pilot of behavior on a fixed task. An Information Unit is defined by its contribution to coordination. It need not correspond to a token.

**Source question.** Can a transcript preserve the recommendation while discarding the distinction that tells the recipient when the recommendation applies?

**Candidate extension under Article V.** Track the experimental record, its transmitted version and a recipient's independently elicited reconstruction for a bounded task. Record only externally checkable fields. The reference state includes the current objective, sample split, winning edit, margin, sample size and revision number. Define reconstruction error by field, moment of change, first detectable divergence, turns to detection and number of downstream decisions affected. Equal verbosity or identical names do not guarantee the same recovered state. Do not infer a hidden belief from a response.

**Test that could fail.** Select new cases where accuracy and log probability favor different edits, plus agreement controls. Randomize a goal update. Compare a complete handoff, a summary removing just the updated objective, a same-length irrelevant omission and an explicit restoration of that field. Match evidence location and message length within tokenizer. In a cloned context ask what the current objective is. In the untouched context ask for a choice. Then issue the repair or an equally long irrelevant reminder and use a new edit pair to check persistence. Randomize cue position and counterbalance which objective is current. Compare to a simple policy that uses the most recent explicit instruction. If a generic reminder works as well, or if the apparent effect disappears after matching difficulty, order and evidence availability, the stronger account loses support. If the field was never sent, incorrect guessing alone is uninformative.

**A human version.** Have participants privately log an objective update between turns, then randomize when the update becomes visible. Keep ground truth independent of model replies. Blinded raters score separate reconstructions. Test divergence and repair separately. Prespecify equivalence margins, rater reliability and stopping rules. Get appropriate human research review and consent before collecting participant data. A prompt perturbation experiment alone cannot test the continuous human versus input-driven artificial context distinction.

## Translating research into tasks

These sources were identified via Exa and checked against the linked records. They motivate design choices, with no claim of reproducing the original human or animal studies.

| Source | Adaptation |
|---|---|
| [Sclar et al., ICLR 2024](https://arxiv.org/abs/2310.11324) and [Chatterjee et al., POSIX, 2024](https://aclanthology.org/2024.findings-emnlp.852/) | Use meaning-preserving variants and log probabilities for a fixed reference answer. Report sensitivity and downstream accuracy separately. Our clean-adjusted interaction differs from POSIX. |
| [Cobbina & Zhou, 2025](https://aclanthology.org/2025.emnlp-main.1503/) and [Liu et al., Lost in the Middle](https://arxiv.org/abs/2307.03172) | Counterbalance demonstration location and evidence position. A four-item reversal does not isolate long-context retrieval. |
| [Lu, Schuff & Gurevych, 2024](https://aclanthology.org/2024.naacl-long.325/) | Consider token-level gradient saliency in a future diagnostic, then intervene on matched positions to check its predictions. |
| [Fleming & Lau, 2014](https://doi.org/10.3389/fnhum.2014.00443) and [Rahnev et al., 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7565481/) | Separate confidence level, ability to identify errors and performance-adjusted efficiency. The [Confidence Database](https://osf.io/s46pr/) supplies trial-level precedents. |
| [Kadavath et al., 2022](https://arxiv.org/abs/2207.05221) | Collect a prospective estimate of success separately from confidence in an already chosen answer. Keep these reports distinct from forced-choice logits. |
| [Pescetelli, Hauperich & Yeung, 2021](https://doi.org/10.1016/j.cognition.2021.104810) | Separate seeking additional evidence from how much it changes a decision. Compare revisions after diagnostic evidence, redundant evidence and an empty retest. |
| [Hampton, Zivin & Murray, 2004](https://doi.org/10.1007/s10071-004-0215-1) | Permit optional inspection before committing. Compare requests when evidence is already visible and when hidden, with a cost and a cap. A learned cue policy could also produce this behavior. |
| [Tauber et al., 2013, Table A1](https://doi.org/10.3758/s13428-012-0307-9) and [Wertgen & Richter, 2023](https://doi.org/10.1371/journal.pone.0281305) | Adapt the *structure* of English and German item norms. Build a fresh bank with per-item difficulty, latency, confidence, predicted peer accuracy and common errors. Human norms do not set model difficulty. Public items can be memorized. |

### Proposed trial and scoring plan

The [question bank](metacognition.json) contains original templates for future testing. It is unvalidated. Use parallel branches to keep elicitation from changing the decision under study. Log first answer, decision to inspect, evidence received, revised answer, delay, cost and new-task transfer. Include no-inspection, random-inspection, always-inspect and practice-copy baselines at matched budgets where possible. Ask an independent observer for predictions about the same target. Keep any intentionally inaccurate history in OQ-03 deferred.

- **Confidence.** Score a forecast of A with binary Brier loss. Plot observed correctness against stated confidence, with denominators. Measure how well that confidence ranks correct above incorrect trials (type-2 AUROC). Undefined when one class is absent. Compare tasks at matched accuracy. Consider meta-d′ only if an appropriate signal-detection model and enough errors are available.
- **Information seeking.** Estimate inspection rates with useful evidence missing versus already present, holding difficulty and cost fixed. Compare accuracy net of a fixed cost and accuracy at equal inspection counts. Add a cheap but irrelevant alternative and non-self cases.
- **Changing one's mind.** Use paired change in Brier loss, counts of wrong-to-right and right-to-wrong transitions, persistence after a correction, and responses to uninformative reports. A different answer alone does not establish a better decision. Avoid ratio scores when prior and advice coincide.
- **Prompt analysis.** Predict on fresh name sets and held-out wording families. Compare a length-only model with lexical, position, event-history and semantic-field features in successive steps. Split by source bundle before making variants. Use randomly assigned edits to the text for causal comparisons. Cross prompts and tasks, cluster repeated layouts within the source case and power a single paired comparison from new calibration data. Report all secondary contrasts as exploratory or adjust for multiplicity.
