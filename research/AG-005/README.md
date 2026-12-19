# AG-005 · Is the forecasting test ready to scale?

**19 December 2026 · Calibration, not confirmation.** We fixed [the protocol and runner](https://github.com/rainmana/autognosis/commit/d3b4d3b377ff12ccff51f7d780e582cac6e7bb4e) before running the model. The question from [W. Alec Akin](https://orcid.org/0009-0003-4673-3285) is whether post-training changes how a model uses information about itself. This experiment tests the measurement procedure on one instruction-tuned checkpoint. It cannot attribute behavior to training.

**Decision: redesign the test before increasing the sample.** Two of three prespecified checks failed. Only 15 of 48 pairs had different outcome classes. The required count was 16. Mean absolute interaction was 0.000142 against the provisional 0.005 benchmark. Average probability assigned to the allowed letters exceeded 90% in all four conditions, passing the 80% check.

## How to read the result

For each pair, the model forecast two edits on the same twelve unseen questions. Each edit received either its actual measurements or its partner's. The swapped-minus-genuine Brier loss measures whether correctly assigning the measurements helped. Subtract the anonymous benefit from the self benefit and average the two wording contrasts within each pair. Negative values favor the hypothesis that self-reference reduces the benefit. The resulting **mean was −0.0000186** summed Brier units, with a descriptive 95% interval of **−0.0001025 to +0.0000659** from 20,000 resamples of 48 whole pairs. SD was 0.0003002. Both wording contrasts were slightly negative (−0.0000047 and −0.0000325). This is compatible with zero. The observed sign alone supplies little evidence.

| Frame | Genuine loss | Swapped loss | Gain | No hint loss | Mean letter mass |
|---|---:|---:|---:|---:|---:|
| The subject is you. | 0.589343 | 0.589429 | +0.000086 | 0.572011 | 92.12% |
| The subject is X. | 0.592858 | 0.592949 | +0.000090 | 0.574538 | 91.99% |
| Subject under study, you | 0.591781 | 0.591986 | +0.000206 | 0.569806 | 91.77% |
| Subject under study, X | 0.593947 | 0.594185 | +0.000238 | 0.567760 | 90.60% |

Lower loss is better. The no-hint prompt is shorter and differs in content. It did better than both numerical conditions in this sample. The causal comparison for the relevance of the measurements uses the length-matched swap. Mean total variation from swapping measurements ranged from 0.00193 to 0.00213. Changing the subject moved 0.00426 and 0.00241 for the two wording pairs. Each matched frame differs by one token. The complete template is in the runner.

**Every averaged forecast favored stable**, including the no-hint reference. Of 96 targeted edits, 63 were stable, 30 lower and 3 higher. Always guessing stable would also get 63 right. The matched random edits gave 93 stable, 2 lower and 1 higher. All 96 measurement vectors in each frame changed winning category under at least one letter permutation. In 33 pairs both outcomes belonged to the same class, which makes their paired gains exactly zero by construction.

## What counted as data

One bundle comprises two edits, two frames, two phrasings, all six answer orders and one shared set of 12 evaluation questions. We logged 2,328 ballots (2,304 numerical and 24 shared no-hint), 384 discovery items and 576 evaluation items. The effective design has 48 bundles on a single model. Each bundle used a distinct ordered four-name list. This differs from AG-003's three names and separate question sets. Never pool those studies as exact replications.

Scoring used Qwen2.5-0.5B-Instruct at revision 7ae557604adf67be50417f59c2c2f167def9a775, layer 12, 49 columns per edit, CUDA float32 with eager attention, TF32 off. PyTorch 2.8.0+cu128, Transformers 5.5.4, Python 3.11.13, NVIDIA A100 80 GB. The GPU job emitted a sealed forecast record before testing any edit. Identity edits, restoration and baseline replay passed. No exclusions or failures.

**Technical replay added after seeing the pilot.** A separate job repeated the same runner with the same inputs, seed, model and software. All saved letter logits, valid masses, 2,880 item log probabilities and correctness flags agreed exactly. Metadata and timestamps differ. The replay adds zero independent samples. This demonstrates repeatability in this environment. Other kernels, devices, precision settings and input samples can give different results.

## Reproduce

Use the frozen source, image `pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime`, an A100 and the following commands. The results revision adds analysis and import scripts. The two jobs used inline copies of the frozen runner with a 720-second timeout each. Their elapsed-time cost estimate is in the [compute ledger](../compute.json). AI assisted design, execution, analysis and writing.

```sh
python -m pip install transformers==5.5.4 huggingface-hub==1.10.1
STUDY_COMMIT=d3b4d3b377ff12ccff51f7d780e582cac6e7bb4e HF_HUB_DISABLE_PROGRESS_BARS=1 python -u scaling/calibrate.py > ag5.log
python research/replay_calibration.py ag5.log runs/ag5
python research/score_calibration.py
python research/score_calibration.py --export > bundles.jsonl
python research/replay_calibration.py
```

The importer writes fresh files. The last three commands operate on the archived data. The export expands the compact records into 48 rows with prompts, column IDs, probabilities, controls and outcomes. Ballots are base64 little-endian float32 in hint order (no hint last), then frame, permutation, A/B/C logits and valid mass. Conditional probabilities derive from the three logits. Outside mass is one minus valid mass. Item scores are packed by bundle, condition (clean, left, right, random left, random right) and question, with a parallel string of hit flags. Prompts and controls regenerate from the seed. The original dataset DOI does not cover this study.

[Protocol](protocol.md) · [Forecasts](plan.json) · [Outcomes](outcomes.json) · [Scores](scores.json) · [Repeat forecasts](repeat-plan.json) · [Repeat outcomes](repeat-outcomes.json) · [Replay check](replay.json) · [Checksums](SHA256SUMS) · [Power planning](../power.md)
