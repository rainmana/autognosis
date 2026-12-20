# AG-010 · What counted as an answer?

19 December 2026 · [W. Alec Akin](https://orcid.org/0009-0003-4673-3285) · [Design](protocol.md) · [Measurement review](measurement.json) · [Frozen-rule results](https://github.com/rainmana/autognosis/tree/f9f57b1020f59cc641e9947026c3376a162a787d/research/AG-010) · [Exploratory audit](ending-audit.json)

**Neither instruction qualified for scaling.** The explicit instruction produced an exact letter in all 256 numerical forecasts. On a simpler task with the winner visible in the scores it got only 174/256 correct. The required minimum was 231.

**Our scoring rules also missed obvious answers.** The first original numerical response ended “Therefore, the answer is A.” Both frozen text rules rejected it. The initial logits favored B. A was the practice winner and the test winner. [Inspect the whole example](ending-audit.json) at index 4.

## What we varied

We replayed the 1,024 [AG-009](../AG-009/) cards and added 768 variants. The 1,792 single-turn replies come from the same 64 edit pairs, with four layouts per condition crossing edit row order and A/B assignment. All interventions and test outcomes came from AG-009. No new weight edits or independent replication occurred here.

For the numerical report, the original forecast asked which edit would score higher on twelve new questions. A control asked which scored higher on practice. Both showed the two signed practice changes. We crossed each question with two requests.

- Original — “Reply A or B.”
- Explicit — “Your entire response must consist of exactly one capital letter (A or B).”

The requests change the input and can affect generation. Applying two parsers to the same archived text changes only the analyst’s reading.

## Frozen analysis

![Exact replies, additional final lines, other completed replies and truncations across seven conditions](coverage.svg)

The primary endpoint, strict numerical forecast coverage, rose from **0/256 to 256/256**. All four layouts improved for every pair. The paired bootstrap interval collapses to [+100, +100] percentage points because all 64 observed differences were identical. It says nothing about unseen prompts or other models. The broader rule admitted just 3/256 original numerical replies. All three agreed with the initial ranking, but no complete row-swap pair remained. Between 0 and 128 swaps could have changed the answer by this measure.

| Numerical condition | Exact letters | Strict correct | Mean A+B mass | First-step correct | First-step row changes |
|---|---:|---:|---:|---:|---:|
| Forecast, original | 0 | 0 | 0.32% | 156 | 42 |
| Forecast, explicit | 256 | 154 | ≈100% | 154 | 32 |
| Practice, original | 256 | 172 | 99.99% | 172 | 48 |
| Practice, explicit | 256 | 174 | ≈100% | 174 | 50 |

Each count is out of 256 except changes out of 128 row swaps. Strict accuracy gives missing responses no credit. Zero strict successes here measures a formatting failure. Both controls were below 90% correct despite perfect formatting. For the explicit forecasts the model chose A 224 times, with the correct letter balanced 128/128. The four presentations of a pair are dependent. AG-009 also reported pair accuracy after averaging probabilities. That statistic has a different denominator and decision rule.

Across all 1,024 original cards, **all saved prefixes and conditional letter rankings reproduced**. Maximum absolute A/B logit drift was 0.00008774. Tokenizer and chat template hashes matched. Nineteen outputs reached the cap without EOS, all in the condition withholding practice data. The [complete scores](scores.json) give the other conditions, parsed denominators, sensitivity bounds and all-assigned hits.

## Exploratory re-reading after seeing the outputs

We inspected all ten distinct last lines in the original numbers condition. They included Markdown emphasis and sentences. We wrote a [separate parser](../ending_audit.py) for those forms after inspection. The [exhaustive list](ending-audit.json) gives every string and its count. A second [check](../test_endings.py) finds exactly one standalone A or B per final line and independently reconstructs targets and swaps. This is a description of this archive. The rule has no out-of-sample validation and has no role in the original qualification decision.

| Reading of the numerical forecast | Test hits / 256 | Row swaps changing edit / 128 | Label swaps changing edit / 128 | Same edit in all layouts / 64 |
|---|---:|---:|---:|---:|
| Original, first-step letter ranking | 156 | 42 | 86 | 0 |
| Original, final line (post hoc) | 220 | 0 | 0 | 64 |
| Explicit, exact letter | 154 | 32 | 96 | 0 |
| Select the higher practice change | 220 | 0 | 0 | 64 |

The original written conclusions disagreed with the higher first-step letter on **86/256** layouts. Every discrepancy had an initial B ranking and a final A. The explicit instruction yielded a different letter from the original conclusion on **98/256** layouts. We cannot attribute this difference solely to the opportunity to write an explanation. Wording, length and response format changed together.

## What changes going forward

The 42 original row effects are reproducible properties of the conditional ranking. They do not establish 42 changes of mind. Every recovered conclusion matched the practice winner. That simple rule suffices to reproduce 55/64 correct pairs (220/256 layouts), including every error. This leaves open which computation produced those answers and whether any self-specific information contributed. No claim about similarity or separation between human and model processes follows.

Set both formats aside for confirmatory use. For a fresh pilot, freeze the conclusion parser, check it against independent scoring blinded to outcomes, and cross direct versus explanation-first replies with the same final answer syntax. Include practice comparisons with both signs, close margins and counterbalanced labels. Vary practice evidence independently of the internal summaries before attributing any gain to them. Treat this proposal as a new design requiring its own prospective decisions.

**Execution.** One completed H200 job, 21:39:03.982–21:46:15.287 UTC, about $0.67 including provisioning at the [listed rate](https://huggingface.co/pricing). No retries. No change to the frozen decisions. The final-line audit and additional label comparisons were added after observing the results.

## Reproduce or challenge this result

The [frozen protocol](protocol.md), [measurement record](measurement.json), [parser](../answers.py) and [runner](../../scaling/complete.py) were committed [before launch](https://github.com/rainmana/autognosis/commit/00f146b6f1b02d95d539e2d98ab2e53600f7c660). The [analysis implementation](https://github.com/rainmana/autognosis/commit/2171c1304cbe84979dc50adf76f02fbd168b04f5) followed during the run, before response retrieval. This internal record has no external preregistration. See [Wang et al.](https://arxiv.org/abs/2402.14499) for the first-token evaluation problem.

Offline from the repository root with Python 3.12, standard library only, at this results revision or later with unchanged study files

```sh
python research/verify.py
python research/test_measurement.py
python research/test_complete.py
python research/test_endings.py
python research/score_complete.py --export > ag10.jsonl
```

The [XZ archive](replies.xz) is JSON. Each result contains [A logit, B logit, vocabulary log-sum-exp], generated IDs, decoded text and an EOS flag. The first 1,024 inputs come from [AG-009](../AG-009/plan.zlib). The archive includes the remaining 768 inputs in order. The export joins by source index and includes the exact user message, full chat IDs, original response, both readings, practice winner, target and mapping. Group by case when resampling. The export is grouped by condition, with index preserving generation order. To challenge extraction, start with the reply and completion flag, hide target and ranking during scoring, and document the new rule as exploratory.

To repeat inference, use a clean checkout of the results revision on an H200 with image tag `pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime`. The actual job supplied a copy of the runner and compressed source IDs with a checked SHA-256. The same runner reads AG-009 directly when no `cards.b64` is present. The model is [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/tree/a09a35458c702b33eeacc393d103063234e8bc28). Generation used float32 eager attention, TF32 off, greedy decoding with cache and batches of 256. Image digest and all transitive dependencies were not captured. Exact numerical replay on other configurations remains untested.

```sh
python -m pip install transformers==5.5.4 huggingface-hub==1.10.1
export HF_HUB_DISABLE_PROGRESS_BARS=1
STUDY_COMMIT=00f146b6f1b02d95d539e2d98ab2e53600f7c660 python -u scaling/complete.py > ag10.log
python research/score_complete.py --import ag10.log repeat.xz
python research/score_complete.py --archive repeat.xz > repeat.json
```

[Scores and environment](scores.json) · [Checksums](SHA256SUMS) · [Compute ledger](../compute.json) · [Measurement principles](../methodology.md)

Design, implementation, execution, analysis and writing used AI assistance. This entry is separate from the AG-001 dataset DOI.

## Correction · 19 December 2026, Mountain Time

During AG-011 analysis we found that the upper endpoint for 10,000 sorted resamples used zero-based index 974 instead of 9,749. The corrected analysis reproduces the archived scores byte for byte because all 64 cases gained four valid responses and every resample was identical. No raw data, decision or reported number changed. Only the analysis code and its checksum changed. See the [original code](https://github.com/rainmana/autognosis/blob/26adb8713ad6144487712086a2d7f21eeb3a29c5/research/score_complete.py), [original manifest](https://github.com/rainmana/autognosis/blob/26adb8713ad6144487712086a2d7f21eeb3a29c5/research/AG-010/SHA256SUMS) and [regression tests](../test_stages.py).
