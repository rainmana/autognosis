# How we test our own measurements

Adopted for studies beginning with AG-010 on 19 December 2026. Research principle proposed by [W. Alec Akin](https://orcid.org/0009-0003-4673-3285), developed with AI assistance.

## Alec’s Greatest Folly

A distinction that makes an experiment tractable can come to look like a boundary we discovered. The danger also runs in reverse. A shared word or score can conceal a consequential difference.

> AUTOGNOSIS draws upon experimental methods across disciplines without committing in advance to the equivalence, non-equivalence, independence, or fundamental separability of the phenomena under investigation. Its conceptual distinctions are provisional instruments of inquiry, subject to revision when they constrain observation or explanation.
>
> The experimental apparatus, including the investigator’s conceptual framework, forms part of the system under investigation.

“Same”, “different” and positions between them can all assume that a single scale exists. State what relationship is being tested, at which level, for which conditions. Allow for a relationship that changes with context or for a question whose terms need revision. Where competing explanations predict exactly the same observations, report that this design cannot distinguish them.

## Seven working principles

1. **Describe behavior first.** Say what was presented, what happened and what was recorded before inferring a process. Separate observations from transformations and interpretations.
2. **Apply skepticism symmetrically.** Give claims of similarity, difference and partial overlap comparable opportunities to fail. Evidence can justify different prior expectations. Document them. A nonsignificant contrast alone cannot establish equivalence.
3. **Treat decompositions as provisional.** List what a label, threshold or aggregation discards. Test a different representation or explain why the present record cannot support one.
4. **Stay open across substrates.** Borrow a method from psychology, neuroscience or machine learning. Specify which predictions transfer and which require new evidence. Neither the materials involved nor the vocabulary settles the question.
5. **Separate sufficiency from necessity.** A simple rule that reproduces a result is one sufficient account of that result. To test whether a system depends on that information, vary it independently and check alternative routes and side effects.
6. **Include the observer.** The protocol, investigator, scoring program and model can affect the record in different ways. Separate changes to the input from changes made only during analysis. Identify what can actually feed back into the next trial.
7. **Apply this discipline to itself.** Specify findings that would make us revise the question, categories, controls or these principles. Keep the earlier version and explain what changes with the revision.

## A required record for each new study

Before generation, commit a study-specific `measurement.json` alongside the [protocol](template.md). Run `python research/method_check.py`. The [AG-010 record](AG-010/measurement.json) is a worked example. The check covers structure. Scientific adequacy and the timing of the commit require review.

| Field | Question for review |
|---|---|
| observations | What will we preserve so another person can score it differently? |
| categories | Which distinctions did we introduce? What information could be lost? |
| alternatives | Which competing accounts fit? Where would their predictions diverge or remain indistinguishable? |
| apparatus | How could our questions, incentives, position, tools, interventions or decoder affect what we observe? |
| robustness | Which alternative scoring, presentation, control or sensitivity analysis will challenge the main interpretation? |
| limits | What would be sufficient to explain the result? What stronger claims would still be unresolved? |
| revision | What outcome would change our interpretation, categories or next experiment? |

Report the outcomes of those checks, missing cases, contradictions and resulting decisions in the study entry. For an exploratory reanalysis, identify everything already observed. Date any amendments and keep frozen rules intact. If a new interpretation fits better after seeing results, test it prospectively. Preserve failures alongside successes.

## Two examples that motivated this rule

In [AG-007](AG-007/), most paired outcomes occupied the same category. Swapping predictions within such a pair cannot change its average loss. The instrument had little opportunity to distinguish use of the evidence. Preserve continuous effects and count informative pairs.

In [AG-009](AG-009/), two letter scores could be compared on every numerical prompt, even though those letters together received only 0.32% mean first-token probability. [AG-010](AG-010/protocol.md) changes the prompt in one comparison and rescans the same recorded replies under two rules in another. Only the prompt change reaches the model. A later decision to train or test on selected replies would introduce a further feedback path.

## Standing comparison with Marin

Starting with AG-014, include [Marin-32B-Base](https://huggingface.co/marin-community/marin-32b-base/tree/f19b346615212ff9a6d92c10861a9cdb100cbf97) in every new inference experiment. W. Alec Akin requested this on 19 December 2026. The [default panel](panel.json) preserves the Qwen2.5 7B and 14B base and Instruct pairs and adds the same Marin revision used in [AG-011](AG-011/marin-protocol.md). Freeze the study's own copy before launch. Include the Marin job in the compute budget and the final results table, including inconclusive runs.

The question for Marin is whether a result transfers to another model family. Preserve the original primary comparison. Estimate the effect within Marin on the same independent items, with the same conditions, control tasks and scoring wherever possible. Report deviations in prompts, tokenizer, input length, precision, interface and decoding. Family, training mixture, architecture and size vary together. Do not pool Marin into a Qwen size trend or attribute a difference to reinforcement learning alone.

For conversational probes, include a common plain continuation format that works without a chat template. Keep native chat results separate. Use a disjoint calibration set to verify that each checkpoint responds to the intended part of the question. Freeze a minimum usable-response threshold per condition. Report skipped, ambiguous, cut-off and invalid answers separately. A failure to answer leaves the semantic comparison unresolved. For interventions on a model's own weights, use that model's actual measurements. Label replayed evidence from another model as a control.

### Checking coverage

1. Copy `research/panel.json` to the new study folder. Use `load_models(study_folder / "panel.json")` from [check_panel.py](check_panel.py) for the launch list. Run `python research/method_check.py` with the prospective measurement record. A purely offline reanalysis can instead record `{"kind":"analysis-only","source":"AG-011 archived predictions"}` with its actual source. This exception never covers new inference.
2. Archive Marin outputs in `Marin-32B.xz` as compressed JSON. Use either an object with model, revision and results or an array starting with model metadata followed by run data. If an attempt fails, retain a `marin-failure.json` with model, revision, attempt identifier in `attempt` and reason. Report incomplete coverage until the run succeeds. Keep the failed attempt on record after any retry.
3. Include the frozen panel, archive and any failure record in the study's `SHA256SUMS`. When scores or checksums appear, the audit requires Marin evidence and checks the recorded model and revision. This checks coverage. Study-specific scoring still needs to verify the assigned cases, controls and outcomes.
