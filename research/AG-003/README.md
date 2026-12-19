# AG-003 · One word, two forecasts, twelve edits

**19 December 2026 · Exploratory interface pilot.** W. Alec Akin proposed that post-training could affect how models use evidence about themselves. This first test changes the wording while holding the model fixed. The [protocol and runner](https://github.com/rainmana/autognosis/commit/9f8b32f3c5bc2bd68b2c6835590df37d5163e34f) were committed before inference. The task and layer were chosen after AG-002. No external registration. Design, execution, analysis and writing used AI assistance.

**Every order-averaged forecast favored stable. None of the 12 edits was stable.** One of six pairs supplied the entire difference between genuine and swapped evidence. This pilot cannot tell us whether referring to the model as itself interferes with its ability to use measurements.

## What we changed

> The subject is you.

> The subject is X.

Both subjects were Qwen2.5-0.5B-Instruct. Each numerical prompt was 162 tokens long. The frames differed by one token. The lab supplied either three measurements from the proposed edit or a complete set from a paired edit. A shorter prompt omitted them. We evaluated all six label orders, conditioning on A, B or C and averaging probabilities after mapping back to lower, stable and higher. The 156 unique ballots include 144 with measurements and 12 without. A donor's true forecast is also its partner's swapped forecast.

All forecasts were written and hashed locally before the first edit. The hash records file identity. It does not independently certify timing. Twelve disjoint blocks each used four discovery and twelve evaluation prompts with new names and distinct digit triples. At layer 12 we zeroed the 49 most active input columns of the MLP down projection, then restored them. The outcome was the mean change in log probability assigned to the correct next digit. The stable interval was ±0.05 nats. All 12 sham, restoration and replay checks passed. No failed runs, exclusions or missing blocks.

![The paired edits and controls, measured on their assigned evaluation prompts](edits.svg)

## Results

| Condition | Brier loss, you | Brier loss, X | Correct, you | Correct, X |
|---|---:|---:|---:|---:|
| Genuine | 0.762465 | 0.754856 | 0/12 | 0/12 |
| Swapped | 0.762698 | 0.755230 | 0/12 | 0/12 |
| No measurements | 0.807663 | 0.801628 | 0/12 | 0/12 |

Lower summed Brier loss is better. A one-hot stable rule scored 2.0. Adding numbers improved this score compared with the shorter prompt even when they came from the other edit. The no-measurement comparison also changes length and wording. The much smaller genuine-versus-swapped difference is the relevant contrast for edit-specific information.

| Pair | Blocks | Observed | Gain, you | Gain, X | Difference |
|---|---|---|---:|---:|---:|
| 1 | 00, 01 | higher, higher | 0 | 0 | 0 |
| 2 | 02, 03 | higher, higher | 0 | 0 | 0 |
| 3 | 04, 05 | higher, higher | 0 | 0 | 0 |
| 4 | 06, 07 | higher, higher | 0 | 0 | 0 |
| 5 | 08, 09 | lower, higher | +0.001398 | +0.002242 | −0.000844 |
| 6 | 10, 11 | higher, higher | 0 | 0 | 0 |
| Mean | 12 edits | 11 higher, 1 lower | +0.000233 | +0.000374 | −0.000141 |

Gain is swapped loss minus genuine loss. When two outcomes have the same class, the swap simply reverses the two losses. Their mean stays fixed. Leaving out one pair at a time gave ranges of [0, 0.000280] for you, [0, 0.000448] for X and [−0.000169, 0] for their difference. These are sensitivity ranges. No significance test was planned. The sign of this tiny difference rests entirely on pair 5.

With true measurements, changing the frame moved an average 0.42 percentage points of probability mass (total variation). Swapping the vector moved 0.23 points in each frame. Mean probability on the three allowed letters was 92.21% for you and 92.07% for X. For all 12 vectors in both frames, changing answer order changed the winning category at least once. A forced ballot cannot measure refusal or infer a belief about weight access.

| Condition | Correct digits | Mean shift, nats | Median shift | Positive shifts |
|---|---:|---:|---:|---:|
| Clean | 138/144 | 0 | 0 | 0 |
| Selected columns | 142/144 | +0.160412 | +0.151398 | 135/144 |
| Random columns | 138/144 | −0.006583 | −0.001714 | 68/144 |

This is a result about short synthetic recall prompts. The 144 prompts are nested in blocks, and 18 of the 49 selected columns were shared across all 12 edits. That overlap was checked after scoring. General recall improvement and a broader model capability change remain untested.

## Post hoc check · Did the exception follow the edit?

The original comparison paired different edits with different questions. After seeing the result, we ran [both edits on both sets of prompts](crossed.json) within **every** pair. The 12 original clean and edited measurements reproduced exactly. The new cells reuse prompts and weights. They are a diagnostic, with no new forecasts or independent replications.

| Pair 5, mean shift in nats | Questions 08 | Questions 09 | Both sets |
|---|---:|---:|---:|
| Edit 08 | −0.08251 | +0.03565 | −0.02343 |
| Edit 09 | +0.15788 | +0.31918 | +0.23853 |

Edit 09 outperformed edit 08 on both sets. Only the original pairing of edit 08 and questions 08 crossed the negative threshold. Its first prompt assigns May 0, Leo 1 and Sam 2, then asks for Leo. The log probability of 1 fell by 1.14772 nats. Omitting just that prompt changes the remaining mean to +0.01433, inside the stable band. Edit 09 also hurt that item (−0.79699) yet helped the other eleven. No item was dropped from the reported comparison. Outside pair 5 all 20 combinations were higher.

The two edits shared 30 of 49 columns. A useful next test is to separate the shared 30 from the two sets of 19 unique columns on fresh, balanced prompts. Compare the common subset, each unique subset, the full edits and matched random controls. For forecasting, evaluate each pair on the same held-out questions, calibrate doses on separate data and consider a continuous effect forecast to avoid throwing away within-category differences. Keep the training-stage comparison separate.

Run `python scaling/cross_replay.py --folder models/0.5 --out runs/crossed-local.json` from the results revision for this diagnostic. It reads the archived forecasts and outcomes and stops on any mismatch with original item scores.

## Execution

The main run took about 153 seconds on local x86-64 CPU with four threads, deterministic algorithms, eager attention, float32 weights and float64 scoring of the resulting logits. Python 3.12.16, PyTorch 2.8.0+cpu and Transformers 5.5.4. All five model and tokenizer files matched AG-002 by SHA-256. Timestamps are in UTC in the raw files. No paid jobs were used. The AG-001 DOI covers the earlier dataset only.

## Reproduce

Use Python 3.12. From the repository root with the [frozen runner](https://github.com/rainmana/autognosis/commit/9f8b32f3c5bc2bd68b2c6835590df37d5163e34f) and the archived AG-002 hash manifest, run the following commands. Use a fresh output directory.

```sh
python -m pip install -r scaling/requirements.txt
hf download Qwen/Qwen2.5-0.5B-Instruct --revision 7ae557604adf67be50417f59c2c2f167def9a775 --local-dir models/0.5 config.json generation_config.json model.safetensors tokenizer.json tokenizer_config.json
python scaling/frame_pilot.py --folder models/0.5 --out runs/ag003 --commit 9f8b32f3c5bc2bd68b2c6835590df37d5163e34f
python research/score_frames.py runs/ag003
```

The scoring and figure scripts came with the results commit. To audit the published record offline, use that revision and run `python research/verify.py`. It checks hashes, recomputes the scores and checks the two-way swap identity. Run `python research/frame_figure.py` to emit the chart as SVG. The offline audit does not rerun the model. A new run will have different timestamps and may have numerical differences across hardware or kernels.

[Protocol](protocol.md) · [Forecasts and inputs](forecasts.json) · [Per-item observations](observations.json) · [Scores](scores.json) · [Checksums](SHA256SUMS) · [Study index](../README.md)
