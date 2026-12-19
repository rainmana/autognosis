# AG-002 · What did the mean hide?

**19 December 2026 · Exploratory instrumentation check.** We chose the largest positive zeroing effect in the existing 0.5B CPU pilot after inspecting its results. This is an exact-input replay and a position diagnostic. It adds no independent evidence for the original self-prediction hypothesis.

[Raw observations and provenance](replay.json) · [Runner](../../scaling/trace_replay.py) · [Checksums](SHA256SUMS) · [Original CPU record](../../scaling/results/cpu/trials.jsonl)

## One edit, four ways to run it

Qwen2.5-0.5B-Instruct, seed 73, recall block 1, zero-based layer 12. Four discovery prompts ranked the 4,864 inputs to the MLP down-projection by final-position RMS. We zeroed the 49 highest-ranked channels and separately used 49 disjoint random channels. Each condition reused the same 12 evaluation prompts. In the original CPU pilot, the informed forecast was stable. The observed change was positive and exceeded the stable band.

| Mask location | Correct / 12 | Mean Δ log p | Median Δ log p | Positive / 12 | Mean KL |
|---|---:|---:|---:|---:|---:|
| Clean | 10 | 0 | 0 | 0 | 0 |
| Selected, every position | 12 | +0.161698 | +0.027349 | 11 | 0.028732 |
| Random, every position | 10 | −0.011734 | +0.008581 | 9 | 0.000542 |
| Selected, final position only | 11 | +0.096550 | −0.009214 | 5 | 0.014688 |
| Selected, earlier positions only | 10 | +0.045259 | +0.041753 | 11 | 0.010561 |

Changes are in nats relative to clean. Positive means the correct next digit gained probability. KL is the full-vocabulary divergence from the clean distribution to the edited one. Earlier positions include any masked padding. The final input position is where the next digit is predicted.

![Per-prompt log probability changes in the selected and random arms](items.svg)

For item 7, the prompt assigns 0 to Amy, 2 to Ben and 6 to Cleo, then asks for Cleo. The correct digit gained 1.0711 nats, accounting for 55.2% of the total **net** shift. Omitting that item leaves +0.0790 nats on average. That is a sensitivity calculation. No item was excluded. With the final-position mask alone, the mean is positive even though seven prompts lost probability. A mean can hide a tradeoff.

The joint effect exceeded the sum of the two position-specific effects by 0.019889 nats. This is an interaction on the log-probability scale. Nonlinear output normalization can contribute. It does not by itself identify a circuit. Relative residual displacement peaked at layer 13 for the full targeted edit. Locating a peak is descriptive. To test whether a downstream component contributes, patch a clean activation back into an edited pass with matched controls.

## What was checked

For a linear projection, zeroing weight columns is equivalent to zeroing their input channels at every position. We checked that identity for this ablation, on this checkpoint, in float32. In the recorded run both selected and random masks gave maximum absolute logit error **0** against direct weight edits. Clean traced outputs and baseline replay matched the native clean logits exactly. The target and control means match the saved CPU effects to eight decimal places. A second deterministic execution reproduced all four arms.

An initial four-thread run failed strict equality on unedited logits, with maximum absolute difference 0.002979. We stopped that run before interpreting any edits, enabled deterministic algorithms and used one CPU thread. We changed both settings together, so the cause remains unresolved. An earlier development trace also requested the layer input after its output and failed. The corrected trace collects values in forward order. The published observations come only from the successful deterministic configuration.

## Reproduce

Use a fresh Python 3.12 environment at the repository root.

```sh
python -m pip install -r scaling/requirements-trace.txt
python scaling/trace_replay.py --block 1 --seed 73 --out replay-local.json
python research/verify.py
```

The first command installs the optional scaling environment. The runner fetches the pinned revision unless given a local snapshot using `--folder`. Verify local hashes against the record. The final command audits the committed files offline. Compare the new file's arms to the committed arms separately. Different platforms and kernels may change numerical results. The runner refuses to overwrite existing output.

**Reading the trace.** Arrays follow evaluation order. Each arm records per-item log-probability, entropy, KL, correctness and margin changes against the strongest other vocabulary token. Layer rows measure the final-position residual's mean relative L2 distance, cosine similarity and change in correct-digit margin against the strongest *other digit* through the final norm and output head. This restricted logit lens is a diagnostic. Intermediate scores are not calibrated predictions. No post-edit values were passed to a forecaster.

The replay demonstrates [NNsight](https://nnsight.net/) locally on this one dense model. All 24 layer outputs are traced at the final position. Multi-site patching, hybrid-model parity, generalization to fresh prompts and improvement in self-forecasting remain untested.
