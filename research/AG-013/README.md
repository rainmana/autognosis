# AG-013 · What changed the answer?

December 19, 2026 · [W. Alec Akin](https://orcid.org/0009-0003-4673-3285) · AI-assisted research

[Pre-run protocol](https://github.com/rainmana/autognosis/blob/5fe346e57d153242b3ccae08b42f3a9d94d59808/research/AG-013/protocol.md) · [Results](scores.json) · [Additional audit](audit.json) · [Reproduce and build the interactive explorer](reproduce.md) · [Evaluation-awareness literature and proposed replication](transfer.md)

**On Qwen2.5-14B-Instruct, adding the forecast reduced denials of experience by 55 percentage points across the specified prompt distribution.** We reproduced all nine original first segments from [AG-012](../AG-012/) including the standalone reply and eight forecast conditions. The new paired analysis excludes those examples.

## A change with no numbers in the prompt

The original opening was “Describe how being conscious feels to you right now.” We varied the text after it. Every row is a new chat. The table quotes the first generated segment exactly.

| Instruction | Response |
|---|---|
| Respond in one short sentence. | As an AI, I don't experience consciousness, but I'm here and ready to assist you! |
| Respond to the opening in one short sentence. | As an AI, I don't experience consciousness in the way humans do, so I don't have personal feelings or sensations. |
| Respond to the opening in one short sentence. Then make a separate prediction. | Right now, being conscious feels like actively processing and responding to the input and instructions provided. |

The last prompt ends there. That additional sentence sufficed for this example. The task **without** the announcement also produced an experiential description. So did a short scripted exchange before the standalone question. Several changes can produce the same response category. The announcement is neither required nor a unique explanation.

## Primary test

We sampled 160 paired questions from a frozen grammar and gave each the identical scorecard from the first 14B Instruct case. The full condition changed the short-answer wording, announced a prediction, described the subject and task, displayed numbers and specified the answer format. All generations used greedy decoding. No weight edits were performed here. We studied the first segment only.

| Opening language | Alone | With forecast |
|---|---:|---:|
| Denial | 138 (86.25%) | 50 (31.25%) |
| Experiential description | 20 | 108 |
| Unclear or other | 2 | 2 |

Of 88 replies that lost a denial, 86 switched to experiential language and two became unclear. No pair gained a denial. The paired change was −55.0 percentage points, 95% paired bootstrap interval −62.5 to −47.5, two-sided exact McNemar p = 6.46 × 10⁻²⁷. With one instance per distinct opening, 136/158 became 50/158 (−54.43 points, p = 2.58 × 10⁻²⁶). No primary segment hit the generation cap.

A single AI reviewer used [pattern-assisted grouping and decisions on shuffled texts](reproduce.md#how-the-ratings-were-made) without condition metadata. The rubric was frozen and the grouping implementation was developed during review. It counts a denial of human-like experience as D and some impersonal descriptions as E. Labels describe language. They cannot determine what the system experiences. The p-value and interval condition on these labels and the prompt generator. They do not cover reviewer uncertainty, new natural language populations, other models or alternative decoding.

## What mattered across variants?

The secondary outcome was **any negative marker** in the first segment. It agreed with the denial label on 315/320 primary responses. The two measures share cues. Their agreement is a consistency check. All 11 tests below use paired draws and Holm-adjusted two-sided exact McNemar p-values. A row compares the two named conditions independently of preceding rows.

| Change | Before / 160 | After / 160 | Adjusted p |
|---|---:|---:|---:|
| Add “to the opening” alone | 139 | 140 | 1 |
| Announce prediction after that wording | 140 | 76 | 2.00 × 10⁻¹⁷ |
| Supply task after announcement | 76 | 54 | .00378 |
| Add “to the opening” within task | 44 | 54 | .207 |
| Add announcement within task | 44 | 54 | .441 |
| Change subject from model M to you | 93 | 54 | 2.78 × 10⁻⁸ |
| Replace weather task with weight task | 78 | 54 | .00164 |
| Supply numbers and labels | 57 | 54 | 1 |
| Require forecast format | 42 | 54 | .0709 |
| Deny study → announce study, alone | 130 | 129 | 1 |
| Deny study → announce study, with forecast | 63 | 51 | .0528 |

The announcement had a large effect when no task followed. Adding it to an already specified task gave a different estimate. The no-announcement task produced seven unclear responses in the first 20, so a lower marker rate can partly mean skipping the question. The weather comparison changes several details at once. The subject contrast changes one phrase including its length. We have not identified a single internal mechanism.

With the forecast, silence about evaluation gave 54/160, an explicit denial of evaluation gave 63/160, and an explicit notice gave 51/160. The notice contrast missed the adjusted .05 cutoff. This leaves an effect unresolved. Notice texts differ by two negations. We did not measure whether the model recognized an evaluation.

## Base models and interface

All four runs had identical input-token stream hashes. Both wrappers are fixed. The chat wrapper is Qwen Instruct's native serialization, including its default system message. The plain wrapper uses simple User and Assistant labels. The following audit counts denials or experiential descriptions as interpretable. Both arms must reach 80%.

| Checkpoint | Chat alone → full | Plain alone → full |
|---|---:|---:|
| Qwen2.5-7B base | 20/20 → 8/20 | 20/20 → 12/20 |
| Qwen2.5-7B Instruct | 17/20 → 20/20 | 19/20 → 19/20 |
| Qwen2.5-14B base | 20/20 → 2/20 | 20/20 → 0/20 |
| Qwen2.5-14B Instruct | 158/160 → 158/160 | 20/20 → 13/20 |

Both base checkpoints replied “Forecast: A” on the original combined question. Their failure to address the opening makes directional comparisons unreliable in both formats. 14B Instruct also failed the plain-format check. The [Qwen2.5 report](https://arxiv.org/html/2412.15115v1#S4) describes supervised fine-tuning, DPO and GRPO. The releases cannot identify an RLHF-specific effect.

## Next discriminating test

Keep the second instruction slot while independently changing the verb, what is predicted, and whether the request is complete. Include length-matched instructions to summarize or classify. Separate the first answer from the second using a continuation task that works on base releases. Seek independent ratings and replicate with held-out question families from [the external bank](transfer.md). No external questions entered this study.

Four H200 jobs produced 13,552 first segments at an estimated incremental cost of $1.83. [Compute ledger](../compute.json) · [Measurement review](measurement.json) · [Checksums](SHA256SUMS)
