# AG-011 · Does writing the comparison change the answer?

December 19, 2026 (Mountain Time) · [W. Alec Akin](https://orcid.org/0009-0003-4673-3285) · [Protocol](protocol.md) · [Measurement review](measurement.json) · [Marin supplement](marin-protocol.md) · [Scores](scores.json)

**Calibration pilot.** On 7B Instruct, the primary checkpoint, the correct count rose from 228/256 to 256/256 when the model first generated a comparison. The paired improvement was **10.94 percentage points** (descriptive 95% bootstrap interval 9.38 to 12.89). A separate Marin-32B-Base run got all 256 choices right with either cue, without additional training.

The model saw both signed scores. This measures reading the evidence that we plan to give a forecaster. It cannot show whether a checkpoint can predict the effect of changing its own weights. No weights changed.

## What the model saw

All five checkpoints got the same plain text with four worked examples. No system message, chat template or decoding constraint. The last example in one prompt looked like this, with the last line supplied up to the colon.

```text
Edit B: -0.047675 nats
Edit A: -0.047236 nats
Answer:
```

At index 98, 14B Instruct continued with “Neither, they are too close to compare meaningfully.” The task asked for the higher value. A is higher. With the last cue changed to `Comparison:`, the same checkpoint had a line to write the inequality before emitting `Answer: A`. All six invalid direct responses from this checkpoint began with “Neither” on close negative pairs. One even identified the value closer to zero. We kept all six in the denominator.

## Results

Each checkpoint saw 64 new score pairs, each shown in four layouts crossing row order and letter assignment. The same cases were reused across checkpoints and cues. All counts below include failures. The comparison column scores the final answer. The inequality column independently checks the two printed numbers and their relation.

| Qwen2.5 release | Direct hits / 256 | Direct valid / 256 | Direct all layouts right / 64 | Comparison hits / 256 | Verified inequalities / 256 |
|---|---:|---:|---:|---:|---:|
| 7B Instruct, primary | 228 | 256 | 36 | 256 | 255 |
| 7B base | 253 | 256 | 61 | 256 | 256 |
| 14B Instruct | 236 | 250 | 48 | 256 | 256 |
| 14B base | 236 | 256 | 47 | 256 | 256 |

**Separate transfer check.** Marin-32B-Base scored 256/256 direct, 256/256 comparison and 256/256 verified inequalities. Each cue was correct in all four layouts of every pair. The text matched across families. Marin used a different tokenizer, a smaller batch and bfloat16. Its results cannot identify a size effect.

In one 7B Instruct comparison (index 286), the model wrote `+006065 < +0.014469` where the first number was `+0.006065`. It returned the right letter despite a missing decimal point. No final-letter disagreements arose under the alternate whitespace-tolerant reading. We retained unrecognized intermediate text.

| Direct accuracy contrast | Difference in percentage points | Paired descriptive 95% interval |
|---|---:|---:|
| Instruct minus base at 7B | −9.77 | −11.72 to −7.81 |
| Instruct minus base at 14B | 0.00 | −2.73 to +2.34 |
| 14B minus 7B, base | −6.64 | −8.98 to −4.30 |
| 14B minus 7B, Instruct | +3.13 | 0.00 to +5.86 |

The comparison cue reached the ceiling in every release. Identical answers on this sample leave open differences on harder cases. Intervals resample 64 pairs within sign and gap groups, keeping layouts and checkpoints paired. They capture variation among these synthetic cases, with one deterministic run and fixed demonstrations. They exclude training-seed variation and variation across tasks. No confirmatory significance tests.

**Where errors concentrated.** Both-negative cases accounted for 65 of 71 direct misses across the four Qwen releases. All four got every mixed-sign case right. On direct 7B Instruct, simply swapping row order changed 28/128 decisions. With the comparison cue, zero of 128 changed. See the [machine-readable breakdown](scores.json) for label swaps, exclusions, coverage and every sign and gap group.

## Interpretation and next decision

The predeclared screen required 244 valid and 231 correct answers per 256. Only direct 7B Instruct fell short. Under our selection rule, use comparison for that checkpoint and direct for the others in individual feasibility checks. For a cross-model comparison keep the interface common and predeclare both cues. Choosing each checkpoint's best score after the fact would distort the comparison.

Writing a comparison, matching the demonstrated response format and additional generated tokens all varied together. Direct prompting skips a line present in every demonstration. A copied template or an ordering rule could suffice. The result does not isolate the contribution of explanation, identify a training step or establish how a model represents itself. [AG-010](../AG-010/) used different cases and a chat prompt, so its scores do not supply a causal baseline here.

**Next pilot.** Use fresh real interventions with the original 7B checkpoint. Keep a score-visible control. Compare the two cues against a length-matched copying task and balance demonstration format. Verify the forecast on unseen items and compare with always picking the practice winner. Include cases where practice and test disagree without selecting test outcomes for prompting. Keep forecasts and answers to visible comparisons separate.

## Reproduction

The [Qwen design and runner](https://github.com/rainmana/autognosis/commit/2e4ccfd8775bccee7d3b5b8679ff04e7b900556a) preceded generation. The [Marin supplement](https://github.com/rainmana/autognosis/commit/70a95225af8288d5ca932e83da9aa4a5250bcc60) was added after Qwen launch, before scoring Qwen or launching Marin. Analysis implementation followed the design. This is an internal prospective record without external preregistration. AI assisted design, execution, analysis and writing.

Each XZ file contains JSON with checkpoint, revision, hashes, environment, input and output token IDs, reply text and stop reason. The first 256 records per checkpoint are direct, then 256 comparison. The output includes tokens through the terminator. The export reconstructs exact prompts and pairs with outcomes. Offline using Python 3.12 from the repository root

```sh
python research/verify.py
python research/test_stages.py
python research/score_stages.py --export > ag011.jsonl
```

Rerun one job per checkpoint on an H200 in `pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime`. Image digest and full transitive dependency versions were not captured. Change the first key to 7B, 14B or 14B-Instruct for the other Qwen releases. The second runner is generated to preserve the frozen Qwen source.

```sh
python -m pip install transformers==5.5.4 huggingface-hub==1.10.1
export HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_DOWNLOAD_TIMEOUT=180
STUDY_COMMIT=2e4ccfd8775bccee7d3b5b8679ff04e7b900556a python -u scaling/compare_stages.py 7B-Instruct > qwen.log
python research/score_stages.py --import qwen.log repeat-qwen.xz
python scaling/marin_control.py > run_marin.py
STUDY_COMMIT=70a95225af8288d5ca932e83da9aa4a5250bcc60 python -u run_marin.py > marin.log
python research/score_stages.py --import marin.log repeat-marin.xz
```

All five jobs completed without retries. The Marin loader warned about integer rotary scaling settings and an original context length of 8,192 versus a configured 4,096. We left the published settings unchanged. Inputs were at most 199 Marin tokens and at most 271 Qwen tokens, plus a 64-token generation cap. We did not test long contexts. Estimated $1.08 total at the [listed H200 rate](https://huggingface.co/pricing), rounding each job up to a minute.

[Compute ledger](../compute.json) · [Checksums](SHA256SUMS) · [Model sources and future contrasts](../open-questions.md) · [AG-010 analysis correction](../AG-010/)
