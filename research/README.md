# AUTOGNOSIS research log

Can a language model forecast the consequences of changing its own weights? Can it use the outcome to choose a more informative experiment? Those are separate questions. We record both good and bad predictions, include controls, and preserve negative findings.

| Date | Record | Status | What we learned |
|---|---|---|---|
| 2026-12-19 | [AG-013 · What changed the answer?](AG-013/) | Paired prompt test | On 14B Instruct, denials fell from 138/160 to 50/160 with a second task. Base checkpoints often skipped the opening. |
| 2026-12-19 | [AG-012 · Rejecting a premise and making a forecast](AG-012/) | Chat and continuation pilot | 14B Instruct challenged the opening in 41/56 screened prompts and explicitly declined the forecast in six. |
| 2026-12-19 | [AG-011 · Signed scores across training stages](AG-011/) | Calibration pilot | 7B Instruct rose from 228/256 to 256/256 after writing a comparison. Marin-32B-Base scored 256/256 both ways. |
| 2026-12-19 | [AG-010 · What counted as an answer?](AG-010/) | Measurement pilot | Both formats failed the control threshold. In a post hoc audit, row swaps changed 42/128 first-step rankings and 0/128 written conclusions. |
| 2026-12-19 | [AG-009 · When order changes the winner](AG-009/) | Context pilot | Reversing four facts changed the winning edit in 12/64 pairs. A practice-winner rule matched the full-report forecast in all 64. |
| 2026-12-19 | [AG-008 · Can three measurements predict the winner?](AG-008/) | Prospective test and replication | The fixed linear predictor missed the threshold twice (157 and 146 of 320). Two halves of each question set agreed on the winner about 90% of the time. |
| 2026-12-19 | [AG-007 · Take the answer away](AG-007/) | Transfer pilot | All 48 scripted forecasts favored lower. None of the 48 edits landed there. Only two pairs crossed a category boundary. |
| 2026-12-19 | [AG-006 · When the answer is in the question](AG-006/) | Positive control | Two formats passed at 7B. The small model missed every stable number in every format. |
| 2026-12-19 | [AG-005 · Ready to scale?](AG-005/) | Calibration | The 48-pair pilot missed two feasibility thresholds. A second GPU job reproduced all saved scores. |
| 2026-12-19 | [AG-004 · The two groups of nineteen](AG-004/) | Exploratory follow-up | On 360 new prompts the two 19-column subsets reproduced nearly the full gap between edits 09 and 08. |
| 2026-12-19 | [AG-003 · Does “you” matter?](AG-003/) | Exploratory pilot | All 12 forecasts favored stable after averaging answer orders. Only one pair separated genuine from swapped evidence. |
| 2026-12-19 | [AG-002 · Where did the recall gain come from?](AG-002/) | Exploratory replay | An activation mask matched a weight ablation. One prompt supplied 55% of the net gain. |
| 2026-12-19 | [AG-001 · Six checkpoints](AG-001/) | Retrospective pilot | No checkpoint beat the constant stable rule. Reordering the choices changed 436 of 486 informed decisions at least once. |

[Prompt and metacognition methods](context-methods.md) · [References](references.md) · [BibTeX](references.bib) · [Sample size and power](power.md) · [Compute estimates](compute.json) · [Open questions](open-questions.md) · [Draft follow-up design](next.md) · [Record template](template.md) · [Dataset](https://huggingface.co/datasets/rainmana/autognosis/tree/462f94e128b85789bbf6ba05cb69a4ec53c50389)

## Attribution

[W. Alec Akin](https://orcid.org/0009-0003-4673-3285) · [Software citation](../CITATION.cff)

**AG-001 dataset citation**

W. Alec Akin (2026). *autognosis (Revision 02d391c)* [Data set]. Hugging Face. [https://doi.org/10.57967/hf/12593](https://doi.org/10.57967/hf/12593)

When citing an experiment, include its study ID, code commit and exact dataset revision. The ORCID iD identifies the researcher. Each release needs its own reference.

## Checking the record

From the repository root, run `python research/verify.py` with Python 3.12. The offline checks validate the checksums of source and result files, rebuild the GPU summary and compare the replay to the earlier CPU observations, rebuild AG-003 through AG-013 scores and figures, and compare the technical repeats. They do not rerun any model. Use the commands in each entry for that. To check an old study after code changes, use the Git revision containing its entry and original sources. Keep the old checksums intact.

## How we keep the log

1. Assign a study ID. Starting with AG-010, commit the [measurement review](methodology.md) before generation. Run `python research/method_check.py` and revisit the seven fields when interpreting results. Before a confirmatory run, commit a dated protocol and the runnable code with a fixed sample size, outcome, exclusion rules, comparator, and decision rule. Record whether and where the protocol was registered. If outcomes have been seen, label the analysis exploratory. Keep discovery, tuning and evaluation items disjoint.
2. Record the exact model revision, tokenizer, environment, numerical precision, code SHA, seeds, prompts, edit locations and controls. Preserve per-item measurements, all ballots, failures and exclusions. Keep information available at prediction time separate from diagnostics computed after intervention. Never silently replace a run.
3. Report absolute effects and denominators alongside paired differences. Define the unit of replication and uncertainty method. Publish missing observations and null findings. Test shams, matching random controls and restoration. Check answer permutations before interpreting predictions.
4. Commit raw records, machine-readable summaries, regeneration instructions and checksums together. Append corrections with date, reason and affected conclusions. Link each public article to a fixed revision. Keep secrets, private prompts and model weights out of the release.
5. Before preparing a paper, review the [NeurIPS checklist](https://neurips.cc/public/guides/PaperChecklist), check redistribution terms, credit contributors, document AI assistance, and archive a frozen release with a persistent identifier. This log is a working record. It does not establish external preregistration or peer review.

The original lab, analyses and initial entries were developed with AI assistance. Generated model notes are observations of behavior. They are unreliable as explanations of the computation.
