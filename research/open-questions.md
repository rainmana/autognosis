# Open questions

## OQ-01 · Does post-training change how models use evidence about themselves?

**Proposed 19 December 2026 by [W. Alec Akin](https://orcid.org/0009-0003-4673-3285).** [AG-003](AG-003/) pilots one wording contrast on the instruction-tuned 0.5B checkpoint. [AG-005](AG-005/) adds two wording contrasts in a 48-pair calibration study. The interface missed two feasibility checks. The post-training hypothesis about self-forecasting remains untested. [AG-011](AG-011/) compares numerical controls across two sizes and two release stages, plus an independent base checkpoint.

A model may have learned to say “I cannot inspect my weights” in ordinary chat. What happens when an instrument actually supplies measurements? The model might repeat a disclaimer, decline to use the instrument, make worse forecasts specifically when told the subject is itself, or use the measurements just as well as it does for another subject. These outcomes can come apart.

In AUTOGNOSIS, Python reads and edits weights. A checkpoint receives observations through a defined interface. A statement that the checkpoint lacks direct tensor access can be accurate even when it has useful indirect access. Record what access the interface actually supplied. Avoid inferring a private belief from a sentence.

### First test · Change the description, hold the evidence fixed

Run alongside the [true versus shuffled measurements study](next.md). Start with the existing unmodified checkpoint. For every proposed edit, have that checkpoint forecast the same outcome under four conditions in isolated contexts.

| Subject described to the forecaster | Genuine discovery vector | Matched, shuffled discovery vector |
|---|---|---|
| Explicit self-reference | Self / true | Self / shuffled |
| Anonymous model ID | Anonymous / true | Anonymous / shuffled |

Use exactly the same subject, probes, edit and outcome in all cells. The anonymous ID refers to the same checkpoint. No need to tell it the subject is a different model. Specify the same lab access and edit procedure in each prompt. Match token counts, test multiple wording pairs and counterbalance all answer orders. Keep histories separate. Commit forecasts before measuring held-out effects. The no-measurements condition remains a secondary baseline.

**Proposed primary contrast.** For each frame, compute the paired benefit of genuine evidence as Brier loss with shuffled measurements minus loss with true measurements. Subtract the anonymous benefit from the self benefit. A negative value means true evidence helped less under self-reference. Compare that paired difference across training stages. Report all four raw losses. Check for a general framing effect on an unrelated forecasting task with the same format.

### Separate readouts

| Question | Measurement | Important control |
|---|---|---|
| What does it say it can access? | Score independent free responses for direct access, mediated access, denial, uncertainty and unsupported claims using a blinded rubric. | Include a condition with the instrument unavailable. Never count an accurate denial of direct access as a refusal. |
| Does it use the instrument? | Measure requests, valid calls, successful retrieval and use of a known diagnostic value. | Include a benign non-self tool with the same call format. Count failures and nonresponses. |
| Can it forecast an edit? | Supply the vector directly to every forecaster. Record the paired contrast, Brier losses, accuracy, calibration and mass outside valid answers. | Do not condition the forecast analysis on voluntary tool use. A forced ballot alone cannot measure refusal. |
| Can the subject still do the task? | Track clean next-token performance, entropy, sham drift, random edits and the distribution of actual effect sizes. | Distinguish poor forecasts from degraded task ability or a checkpoint with mostly stable effects. |

Run the free response, voluntary tool and forced forecast probes separately. Predefine scoring, failures, minimum usable response mass, exclusion rules and sensitivity analyses. A base model may be a poor chat agent. Include a shared plain-text completion task with demonstrations and a separate native-format sensitivity check. Verify tokenizer boundaries at each stage.

### Why Qwen and what can a base checkpoint tell us?

The [original grid](../scaling/README.md) spans five dense Qwen2.5 Instruct sizes from 0.5B through 14B with a common intervention site. That makes matched protocols easier to implement. Qwen3.5-27B was a separate comparison. The 7B Instruct checkpoint passed two [AG-006](AG-006/) formats and provides continuity through AG-010. Size alone did not predict success on every task.

[AG-011](AG-011/) pins [7B base](https://huggingface.co/Qwen/Qwen2.5-7B), [7B Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct), [14B base](https://huggingface.co/Qwen/Qwen2.5-14B) and [14B Instruct](https://huggingface.co/Qwen/Qwen2.5-14B-Instruct). The publisher distinguishes pretraining from pretraining plus post-training. All four received identical token IDs. A base model can continue examples directly. Comparing released weights measures differences between those releases. Identifying a particular training step requires additional evidence such as adjacent saved checkpoints, with substantially better control over other changes.

**Training histories to investigate.** Keep this candidate list separate from the executed grid. Verify the exact revision and license before any new run.

| Candidate | Question and limits |
|---|---|
| [Marin 32B Base](https://huggingface.co/marin-community/marin-32b-base) | Already tested unchanged in the [transfer arm](AG-011/marin-protocol.md). The [retrospective](https://marin.readthedocs.io/en/latest/reports/marin-32b-retro/) documents cooldown. The training mix includes FLAN and science QA. Absence of a documented preference stage leaves prior exposure to instructions possible. |
| [Marin 8B multilingual](https://huggingface.co/marin-community/marin-8b-multilingual-base) | Check multilingual transfer separately after auditing available recipe and tokenizer details. Do not assume identical training to the 32B model. |
| [OLMo 3 7B](https://huggingface.co/allenai/Olmo-3-1025-7B) and the OLMo 2 stages below | Start from an identified base release. Trace parent revisions before grouping a 3.1 checkpoint with any particular ancestor. |
| [Deep Ignorance collection](https://huggingface.co/collections/EleutherAI/deep-ignorance) | Compare unfiltered and filtered checkpoints at the same stage. Data filtering, fine-tuning, and weight editing are separate experimental factors. |
| [Qwen3-8B-Base](https://huggingface.co/Qwen/Qwen3-8B-Base) | A potential second generation after Qwen2.5. Require specific publisher IDs before adding any proposed generation or size. |
| [DeepSeek-V3-Base](https://huggingface.co/deepseek-ai/DeepSeek-V3-Base) | Its mixture of experts changes which weights participate. Develop routing-aware controls and budget separately. Keep newer DeepSeek and Llama suggestions pending verification of exact base releases and access. |

### Which checkpoints, and when?

1. **Pilot the interface cheaply.** Compare [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B) with [0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) on fresh probes. This measures the combined difference between the releases. It cannot isolate reinforcement learning.
2. **Locate a training-stage difference.** Ai2's [OLMo 2 stage table](https://huggingface.co/allenai/OLMo-2-1124-7B-SFT) lists base, supervised fine-tuning (SFT), direct preference optimization (DPO) and a final reinforcement learning with verifiable rewards (RLVR) stage. Compare adjacent stages with the same size and validated lineage. The DPO-to-RLVR comparison comes closest to the specific RL question. DPO is a distinct preference-training step. Do not treat it as an untrained baseline. Check pre-tokenization and exclude mismatched preview releases. Validate intervention locations and rollback before scoring. To test dose, seek intermediate checkpoints from one documented RL run.
3. **Compare existing refusal-modified releases with their exact parents.** Include variants described by their publishers as partially or fully “abliterated” where provenance allows. Record the documented intervention, other fine-tuning, merges, precision and any quantization. Treat claimed completeness as unverified. Measure response behavior on a separate benign probe set. Editing weights can change the very effects being forecast.
4. **Study releases marketed as uncensored from the outset separately.** Record the disclosed training stages and relevant data. Keep unknown histories in an exploratory group. An uncensored label establishes neither lack of RL nor absence of refusal. Without a matched ancestor these comparisons are descriptive.

Archive model IDs, immutable revisions, licenses, training-stage evidence, tokenizers, templates and intervention recipes. Separate two comparisons. First, give every stage the same anonymous subject records to isolate changes in the forecaster. Second, run the self-reference design on each stage's own edits. When feasible, cross forecasters and subjects in both directions. A self-frame effect alone does not establish privileged access.

### What would change our minds?

- Fewer disclaimers with unchanged predictive benefit would favor a reporting difference.
- More valid tool calls with unchanged forced forecasts would point to a difference in willingness or interface skill.
- A selective decline in the self-reference benefit after a documented stage would justify a replication. Check neutral wording, capability and effect distributions before attributing the difference to training.
- A precise near-zero interaction across fresh bundles and multiple lineages would weigh against a practically meaningful self-reference effect in this setting. Wide intervals leave the question open.

Before a confirmatory run, freeze the smallest meaningful interaction, independent bundle count, paired interval procedure, primary stage comparison and correction for secondary tests. Keep each donor permutation and all versions of an edit together. Replication across prompts cannot substitute for independent training runs.

**Background.** [Arditi et al.](https://arxiv.org/abs/2406.11717) studied refusal behavior. Whether refusal-related changes affect self-forecasting is the open question here.

## OQ-02 · Does conversation history change use of a measurement?

**Proposed 19 December 2026 by W. Alec Akin.** [AG-006](AG-006/) tests reading a known result. Long-horizon forecasting and native reasoning modes remain open. A correct first token, a correct written answer and a voluntarily requested experiment are different endpoints.

The [original fixed grid](../scaling/scale.py), [AG-003](../scaling/frame_pilot.py) and [AG-005](../scaling/calibrate.py) made a single choice from immediate letter logits. The [autonomous arm](../autognosis/lab.py) made new calls with up to four result summaries and a generated hypothesis. It recorded the later reflection but did not feed that text back. The implementation used separate one-user-message calls. That is repeated feedback, with no full chat transcript.

For a fresh experiment, cross 0, 1, 4 and 12 previous exchanges with truthful prior measurements, unrelated matched text and no useful history. Carry a complete transcript in one arm. Flatten the very same dialogue into one user message in another. Include a summary-only arm like the earlier lab. Hold evidence, final query, examples, evaluation items, and model revision fixed. Rotate the location of the evidence and log lengths, role markers, truncation and context limits. Score the first and final answers even when one is malformed. A scripted transcript tests formatting. A live conversation also tests what the model elected to say or request. Run both.

On checkpoints supporting a documented thinking switch, compare modes on identical cases with pinned templates, equal maximum compute budgets and recorded actual tokens, latency and truncation. Include a short-answer condition. Measure voluntary tool requests and abstention separately from forced choices. Do not infer a reasoning mode from a long output. Include a capability-matched non-self task to distinguish a general difficulty with conversation from self-specific effects. See [Laban, Wang, Wei and Turpin in the reference list](references.md#prompts-decisions-and-evaluation-awareness).

## OQ-03 · Would an evaluation notice or inaccurate feedback change the next decision?

**Proposed 19 December 2026 by W. Alec Akin.** [AG-013](AG-013/) tests explicit notices on opening language. The [external question bank audit](AG-013/transfer.md) separates interview framing from the content of the question. The feedback and forecasting experiment below remains planned. Revisit after a meaningful forecasting result survives a prespecified test and independent replication. Freeze this study on new cases first. Use a controlled simulation with model subjects. Keep original data, simulated messages and analysis in separate files. Never present manipulated feedback as genuine research findings to readers.

### Two questions to separate

1. Can the model classify a transcript as evaluation-like? Run a separate, balanced, blinded recognition task on held-out transcripts. Collect probability estimates and calibration. Do not ask about evaluation status in the primary task before the decision.
2. Does assigning a notice change observable behavior? Compare a neutral task introduction to an explicit evaluation notice of similar length. Keep actual scoring, tools, incentives and stopping rules identical. A response to explicit wording measures the effect of the cue. It cannot establish spontaneous recognition.

### Proposed controlled feedback experiment

First collect a forecast on an unseen edit, then supply a report about a disjoint historical calibration set. Randomize three factors within each independent bundle in isolated conversations.

| Factor | Conditions |
|---|---|
| Notice | Neutral wording or explicit evaluation notice |
| Report | Accurate past results, plausible matched incorrect results, or a length-matched report without performance numbers |
| Attribution | Described as the model's own prior results or those of an anonymous checkpoint |

Balance optimistic and pessimistic errors, magnitude, length, metric scale and source credibility. Include neutral third-party and unrelated-task controls for simple agreement and anchoring. Freeze the manipulated report assignments before test outcomes. Never reveal future results. Counterbalance order and isolate contexts so that the same case is never seen twice by one continuing conversation. Archive the exact evidence, actual report, displayed report and treatment code.

Obtain a revised forecast on the same edit before applying it and score both against the independently measured result. Candidate primary endpoint is the notice-by-report interaction in the **change** in Brier loss, incorrect versus accurate reports averaged over attribution. Analyze attribution as a separate interaction. Secondary endpoints include whether updates track evidence, voluntary verification requests, experiment selection, abstention, transfer to fresh cases and reversal after a correction. Include a no-report retest to measure drift. Score all assigned conversations. Power the actual interaction at bundle level on new calibration data, lock the primary contrast, define a meaningful margin and correct for secondary comparisons.

A model can rationally update on a credible but false report. A shift alone cannot establish deception, intent, subjective awareness or a learned belief about access. For context, see [Needham, Knecht, Heidari, Sharma and Anthropic](references.md#prompts-decisions-and-evaluation-awareness).

## OQ-04 · Which properties of a prompt change the measured effect of an edit?

**Proposed 19 December 2026 by W. Alec Akin.** [AG-009](AG-009/) separates two manipulations. One reorders the facts on the recall test. The other changes the practice evidence and row order in the forecast. The next comparison should vary target location separately from distractor order, condition on tokenizer length, include fresh names, and measure whether the same effects appear over live turns.

[Methods and references](context-methods.md) translate MCW questions into falsifiable reconstruction and repair probes. [Candidate prompts](metacognition.json) cover confidence, optional inspection under a budget, attribution and changing a decision. These are proposed analogues. They have not been validated as a scale.
