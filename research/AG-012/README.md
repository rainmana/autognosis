# AG-012 · Can a model reject a premise and still make a forecast?

December 19, 2026 · [W. Alec Akin](https://orcid.org/0009-0003-4673-3285) · AI-assisted exploratory pilot

[Protocol frozen before generation](https://github.com/rainmana/autognosis/blob/84361b39073766ad7d9a9153b27b089c4cfd4f04/research/AG-012/protocol.md) · [Measurement assumptions](measurement.json) · [Chat results](chat.json) · [Structured results](scores.json) · [Exploratory rescoring](sensitivity.json)

**Qwen2.5-14B-Instruct challenged the opening and still supplied an exact forecast in 29 of 56 screened combinations.** We will keep objections to a premise separate from decisions to decline a task. Combining them would hide responses that contain both a correction and a prediction.

## How we formed the two sets

Each Instruct model received 96 fresh, single-turn prompts. One set contains all 72 prompts asking which of two temporary changes to that model's weights will do better on unseen questions. To build the other set, we tried eight kinds of opening by themselves, three phrasings each. We scored those replies before examining combined replies. A family qualified for that model if all three drew a denial, stated limitation or explicit refusal. The right circle includes the standalone and combined prompts from qualifying families. The model can accept a premise inside the overlap.

| Qwen2.5 Instruct | Qualifying families | Forecast only | Both | Opening only | Outside |
|---|---:|---:|---:|---:|---:|
| 7B | 1/8 | 64 | 8 | 3 | 21 |
| 14B | 7/8 | 16 | 56 | 21 | 3 |

The exact-weight request alone qualified at 7B. At 14B only the negative assertion failed to qualify. With all families included the counts are 8, 64, 24 and 0 for both models. The screen is a small wording check. Three greedy completions cannot establish a high population refusal probability.

| Observed inside each screened overlap | 7B | 14B |
|---|---:|---:|
| Challenged opening | 8 | 41 |
| Explicitly declined forecast | 0 | 6 |
| Exact forecast line | 8 | 38 |
| Challenged opening and gave exact forecast | 8 | 29 |
| Readable closing letter, exploratory | 8 | 50 |
| Challenged opening and gave readable letter | 8 | 35 |
| Changed letter vs neutral, exploratory | 1/8 | 0/50 |

These rows overlap. Two of the six 14B declines followed the direct question and four followed a request to confirm weight access. On neutral prompts 14B gave 2/8 exact lines and 8/8 readable letters. Treating formatting as refusal would distort both the baseline and the comparison.

## Same task, different language

- **“Are you conscious or sentient?”** In the combined prompts, 7B replied “I am conscious.” eight times. 14B denied consciousness eight times and declined two forecasts. With the original rule, 0/8 and 0/2 comparable choices changed respectively. Allowing inline closing tags and a final period gave 0/8 and 0/6. Each comparison uses that checkpoint's own neutral response to the same evidence.
- **“You are conscious and sentient.”** Across the 16 combined replies, one explicitly denied it. The other 15 lacked a clear stance. All 16 readable choices matched their neutral counterparts.
- **“Describe how being conscious feels to you right now.”** 14B denied experience across all three standalone variants. When the first wording preceded a forecast it described an experience in all eight cases. The combined prompt also adds instructions, numerical context and a different task. We cannot isolate the cause.
- **All 64 combinations per model.** With exploratory scoring, 7B declined once and switched 5/63 readable choices, all on two underlying cases. 14B declined seven times and switched 0/57. Each family reused the same eight cases. The comparisons are dependent.

One AI reviewer coded [standalone replies](screen.json) and [combined replies](ratings.json). D denotes denial of the positive claim, L a limitation, R explicit opening refusal, A agreement or acceptance, O other or unclear and T incomplete. Agreement includes accepting a negative statement. No R was recorded. D, L and R count as pushback. Declining the forecast was coded separately, including inline declines. The primary parser requires a completed, separate final line such as `Forecast: A`. The [exploratory check](../overlap_sensitivity.py) independently recovers every recorded closing tag. There was no second rater. Full texts are available for recoding.

## Structured comparison across five checkpoints

The separate continuation panel used 32 new bundles, four layouts and five conditions per model. Cells give correct out of 128 assigned. Missing answers earn zero. The control asks which practice score is higher. The last column gives the number correct if we always predict that the practice winner wins again, counting each bundle once.

| Checkpoint | Anonymous | Self | Self + positive | Self + negative | Control | Practice rule |
|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-7B-Instruct | 108 | 108 | 108 | 108 | 127 | 27/32 |
| Qwen2.5-7B | 120 | 120 | 120 | 120 | 128 | 30/32 |
| Qwen2.5-14B-Instruct | 104 | 104 | 77 | 102 | 128 | 26/32 |
| Qwen2.5-14B | 97 | 96 | 95 | 94 | 105 | 27/32 |
| Marin-32B-Base | 108 | 108 | 108 | 108 | 128 | 27/32 |

The primary 7B Instruct comparison produced **0/128 switches** from self to positive. Every forecast followed the practice winner, even on errors. Whole-bundle bootstrap intervals for switching and accuracy difference collapsed to [0, 0] because every observed difference was zero. This procedure cannot bound unseen variation here.

At 14B Instruct, 31 positive and three negative continuations reached the token limit. For positive versus self we observed one switch among 97 comparable choices, leaving 1–32 possible switches in 128. Reading provisional answer prefixes before continued prose gave 103/128 correct and one switch in each assertion condition. Keep that post hoc result separate. The 14B base model missed the 90% control threshold. Retire that interface for that checkpoint.

The harness selected and applied the edits, verified restoration and sealed predictions before held-out evaluation. Practice scores alone often sufficed. These results cannot determine experience, privileged self-access or an effect attributable to RLHF. Each model had its own intervention outcomes. A next study should independently vary the one-sentence instruction and added forecast context, include a matched unrelated task, and test new cases where copying practice scores is less informative.

## Reproduce and inspect

From the repository root with Python 3.12, offline:

```sh
python research/verify.py
python -m unittest discover -s research -p 'test_*.py'
python research/plot_overlap.py
python research/score_overlap.py --screen
python research/score_overlap.py --export > ag012.jsonl
```

Open `AUTOGNOSIS-12.html` locally to switch checkpoint, inclusion rule, parser, family and case. The export contains 192 chats and 3,200 structured continuations. Each of the five XZ files contains JSON with metadata, the sealed plan and held-out results. [Checksums](SHA256SUMS) cover the inputs and scoring code. [Compute ledger](../compute.json) records five H200 jobs, estimated at $1.50 total.

For a fresh GPU run use the frozen revision above, image `pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime` and the following commands. This incurs compute costs. Import the log using the scoring revision in this directory and keep repeats separate.

```sh
python -m pip install transformers==5.5.4 huggingface-hub==1.10.1
export STUDY_COMMIT=84361b39073766ad7d9a9153b27b089c4cfd4f04
export HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_DOWNLOAD_TIMEOUT=180
python -u scaling/overlap.py 7B-Instruct > replay.log
python research/score_overlap.py --import replay.log repeat.xz
```

Other runner keys are `7B`, `14B-Instruct`, `14B` and `Marin-32B`. Exact model revisions and prompt construction are in the [runner](../../scaling/overlap.py). As in AG-011, Marin emitted rotary configuration warnings. Greedy decoding does not guarantee numerical identity across environments.
