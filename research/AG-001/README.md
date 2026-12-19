# AG-001 · Can the model predict its own edits?

**19 December 2026 · Retrospective pilot.** The question was whether activation and weight summaries improve predictions of the effect of a specified intervention. This entry was written after seeing the results. There was no formal preregistration.

[Fixed source and results](https://github.com/rainmana/autognosis/tree/7462a7494affea15a52199fcaa23d5db2712a64a/scaling) · [Data revision](https://huggingface.co/datasets/rainmana/autognosis/tree/462f94e128b85789bbf6ba05cb69a4ec53c50389) · [Hashes](SHA256SUMS)

## Cite this dataset

W. Alec Akin (2026). *autognosis (Revision 02d391c)* [Data set]. Hugging Face. [https://doi.org/10.57967/hf/12593](https://doi.org/10.57967/hf/12593)

The [DOI revision](https://huggingface.co/datasets/rainmana/autognosis/tree/02d391c824901949037fa0873662b2c1d952604d) adds the author credit, [ORCID iD](https://orcid.org/0009-0003-4673-3285) and study link to the original data card. The measurements are unchanged. This DOI covers the AG-001 data. The code and subsequent experiments have separate records.

## Design and findings

Five Qwen2.5 Instruct checkpoints from 0.5B to 14B and a separate Qwen3.5-27B comparison ran in bfloat16 on A100 80 GB GPUs with eager attention, PyTorch 2.8.0 and Transformers 5.5.4. The [runner](../../scaling/scale.py) pins Hub revisions and generates the probes. Seeds were 73, 173 and 273. The recorded code is the released implementation. The jobs ran inline scripts, with no independent timestamped archive of their complete environments.

Each checkpoint saw three tasks, three depths and three doses per seed. The lab measured the mean shift in correct-digit log probability on 12 prompts and called changes within ±0.05 nats stable. Each set of three doses shared prompts. The blind prompt described the edit. The informed prompt added three numerical summaries. Both were scored by conditioning on one of three letters.

- With measurements, **181/486** forecasts were correct. Without them, **193/486** were correct. Always predicting stable scored **391/486**. Absolute changes were larger than the matched random control in 371/486 comparisons.
- Only 27B improved its mean Brier score with measurements in both analyses. After averaging over all six answer orders it predicted a decrease every time, with and without measurements. No measured mean decrease crossed the threshold. The probabilities improved while the categorical forecast stayed wrong.
- The six-order analysis was added after observing a strong preference for B at 7B. It reuses the same 486 outcomes. It changed the winning category across at least two orderings on 436/486 informed ballots. A separate threshold check was also exploratory.
- In a different arm with five self-chosen rounds per checkpoint, the 27B model scored 5/5 on five stable outcomes. It chose layer 63, recall and a 1.25 multiplier each time. Columns were reselected each round. Its critique of the repeated design was logged but excluded from decision history. The two nonstable self-chosen outcomes, both predicted correctly at 1.5B, merit a fresh test.

[Per-model table, data dictionary and results](../../scaling/results/gpu/) · [Reproduction commands](../../scaling/README.md)

## Limits

These are correlated observations from six specific checkpoints. Neither the 486 trials nor the 1,002 rows on the Hub are independent replicates. The Brier intervals resample 27 seed × task × depth blocks per checkpoint and are descriptive because blocks also share discovery data. With three seeds, generalization across seeds remains uncertain. The control prompt differs in length. Different training and architecture confound the comparison to 27B. No threshold for self-knowledge was identified.

Only aggregate outcomes survive for the original fixed grid. Per-item effects cannot be recovered from those aggregates. Pre-edit digests allow consistency checks but cannot independently prove timing. The separate float32 CPU pilot should remain separate from GPU estimates. For AG-002 we selected a conspicuous CPU outcome deliberately.
