# Open questions

## OQ-01 · Does post-training change how models use evidence about themselves?

**Proposed 19 December 2026 by [W. Alec Akin](https://orcid.org/0009-0003-4673-3285).** [AG-003](AG-003/) pilots one wording contrast on the instruction-tuned 0.5B checkpoint. [AG-005](AG-005/) adds two wording contrasts in a 48-pair calibration study. The interface missed two feasibility checks. The post-training hypothesis remains untested. There is no registered stage comparison.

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
