---
pretty_name: AUTOGNOSIS weight intervention forecasts
language:
- en
tags:
- mechanistic-interpretability
- self-prediction
- ablation
configs:
- config_name: default
  data_files:
  - split: test
    path: trials.jsonl
---

# AUTOGNOSIS · CPU pilot

Can an instruction model forecast the effect of a temporary change to its own weights? These are completed, measured CPU runs with float32 arithmetic, seed 73, and 12 evaluation examples per intervention. The counts below show how many effect categories were predicted correctly. Only completed checkpoints appear.

| Model | Trials | With measurements | Without measurements | Always stable | Brier gain |
|---|---:|---:|---:|---:|---:|
| Qwen2.5 0.5B | 27 | 17 | 17 | 24 | -0.1021 |
| Qwen2.5 1.5B | 27 | 6 | 6 | 22 | -0.0161 |

A positive Brier gain means the probability forecasts improved with activation summaries. A negative value favors the blind prompt. The blind prompt describes the intervention but omits the measurements. It is shorter, so this comparison does not isolate numerical information alone. The always-stable baseline is important because many edits have small effects.

## How to read each row

The 27 interventions at each size form nine blocks of three doses. Every dose in a block uses the same inputs. The three tasks are retrieving a digit associated with a name, copying the first digit and predicting the first digit of a sum. The intervention scales the top 1% of MLP output columns by 0, 0.5 or 1.25. The control scales a random disjoint set in the same layer. All input data are programmatically generated. No user prompts or model weights are included.

The fields informed and blind are categorical predictions made before the edit. The probability arrays use lower, stable and higher order. Target and control denote changes in mean correct-token log probability, expressed in nats. The actual label is stable for an absolute change of at most 0.05 nats. Baseline, target and control hit counts refer to next-token accuracy on 12 prompts. Each seed has just nine matched blocks. Treat intervals as descriptive. There is no established threshold for self-understanding.

[Code, protocol and pinned revisions](https://github.com/rainmana/autognosis/tree/main/scaling) · [Raw observations](https://github.com/rainmana/autognosis/blob/main/scaling/results/cpu/trials.jsonl)

Reference runtime uses Python 3.12, PyTorch 2.8.0 CPU and Transformers 5.5.4. The GPU protocol is separate. The 27B checkpoint belongs to Qwen3.5 and should be analyzed separately even when those measurements are available.
