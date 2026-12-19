# AG-008 · Can three measurements predict which edit will do better?

19 December 2026 · [W. Alec Akin](https://orcid.org/0009-0003-4673-3285) · [Prospective protocol](protocol.md) · [Pre-run commit](https://github.com/rainmana/autognosis/commit/81fe9e55ef322a4a717513a411a13aced7319bfe) · [Results](scores.json) · [Checksums](SHA256SUMS)

**Question.** Before asking a language model to use three summaries of its own internals, can an ordinary linear predictor use them to order two edits? This is a prerequisite check on one prediction method. The language model supplied activations, weights and recall scores. It made no forecasts in this study.

**Neither sample met the decision rule.** We needed 176 correct orderings in each sample. Both intervals include chance and exclude the 60% design target. The fitted rule showed no detectable advantage. There is still room for small improvements, a different fit, nonlinear relationships or different measurements. The study tests no hypothesis about model self-awareness.

| Sample | Correct | Accuracy | Difference from chance | Exact 95% CI | One-sided p |
|---|---:|---:|---:|---:|---:|
| 80107 | 157/320 | 49.0625% | −0.94 pp | 43.46–54.68% | 0.6522 |
| 80207 | 146/320 | 45.625% | −4.38 pp | 40.07–51.26% | 0.9476 |

The p-values test for **better** performance. We did not test for below-chance accuracy. There were no ties on the primary comparison, missing pairs, exclusions, retries or changes to the frozen rule. Identity, exact rollback, replay and mask parity checks passed in both jobs. The technical smoke test on a smaller CPU model contributed no study data.

**A useful secondary result.** Treat each half of a pair's 24 questions as a separate measurement. The two halves picked the same winning edit in 290/320 (90.6%) and 285/320 (89.1%) pairs. This is descriptive agreement on new digit assignments for the same four names. It suggests trying the measured effect of a temporary edit on a few practice questions as a predictor for fresh questions. This check reuses the same edits and does not independently validate that future experiment.

| Prespecified diagnostic | First sample / 320 | Replication / 320 |
|---|---:|---:|
| Always left | 150 | 157 |
| Always tie, strict scoring | 0 | 0 |
| Flip every forecast | 163 | 174 |
| Randomly swap within pairs | 176 | 160 |
| Peak RMS, fitted sign | 152 | 159 |
| Energy share, fitted sign | 152 | 145 |
| Weight norm, fitted sign | 145 | 164 |

The randomly swapped diagnostic happened to get 176 in the first sample. It got 160 on replication. It was a single prespecified random draw, with no claim of significance. The diagnostics are correlated, use the same outcomes and were never candidates to replace the primary predictor.

![Two samples and joint power under the prespecified design](accuracy.svg)

## What counts as one observation?

Each pair starts with four names. Two separate sets of four practice prompts select two alternative edits. For each edit we identify 189 columns by the final token's root mean square activation in the input to the MLP down projection at layer 14, counting from zero. We temporarily mask those columns at all token positions. Both edits face the same 24 new questions. We measure which edit produces the higher average log probability for the correct next digit. This includes cases where both edits make things worse. A higher probability need not change the most likely answer.

The model was Qwen2.5-7B-Instruct at revision `a09a35458c702b33eeacc393d103063234e8bc28`. The design generated 640 pairs, 1,280 targeted edits, 5,120 practice prompts and 15,360 held-out questions. Each held-out question has a clean score and two edited scores. The 46,080 scores give **640 comparisons**. The samples share one model, task, analysis and generator. Replication here uses a second independent draw of synthetic examples with the same implementation. It says nothing directly about other checkpoints or training stages.

## Forecasting rule

We fit a linear model without an intercept on the 24 pairs in [AG-007](../AG-007/). The only features are the three values rounded exactly as in its prompts. Write Δ for left minus right.

```text
predicted difference ≈ −0.032782 × Δ peak activation RMS
                       +0.626410 × Δ energy share
                       +0.019129 × Δ selected weight norm
```

The [runner](../../scaling/rank.py) uses full precision coefficients. Predict left if the sign is positive and right if negative. Ties on either side count as failures. No threshold for how much of a difference matters to recall was imposed. In contrast to AG-007, pairs whose two edits are in the same category still count. Even differences smaller than the measurement noise can receive credit, so we also check how often the measured order persists across the two halves.

## Statistical commitments

We fixed a one-sided exact test against 50% and a 60% design target before running either job. The first integer with a tail probability below 0.05 is 176 out of 320. Success requires *both* samples to pass separately. The two-sided 95% exact intervals describe accuracy. They are distinct from the one-sided decision rule. We give no separate success claim for pooled data, individual features or secondary checks.

| Underlying accuracy | Chance one sample passes | Chance both pass |
|---:|---:|---:|
| 50% | 4.15% | 0.17% |
| 55% | 52.31% | 27.37% |
| 60% | 96.96% | 94.01% |
| 65% | 99.99% | 99.98% |

These calculations assume independent draws conditional on the fixed predictor, checkpoint and prompt generator. They do not measure uncertainty from retraining the model or choosing a different development sample. Even a replicated result against chance would need a separate test to establish performance above 60%. For the exact procedure see [SciPy binomtest](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html). The [locked analysis](../rank_stats.py) sums binomial probabilities directly. An independent implementation checks these numbers and fits the coefficients again using NumPy and SciPy.

## Reproduce and audit

For a quick check from the repository root use Python 3.12. The first three commands use only the standard library. Use a fresh environment for the optional reference tests.

```sh
python research/verify.py
python research/score_rank.py
python research/score_rank.py --export > ag8-pairs.jsonl
python -m pip install scipy==1.17.0
python research/test_rank.py
```

To rerun inference in a separate environment, use the GPU image `pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime`, an A100 80 GB and the frozen runner. The original jobs used inline copies. Each job emits a digest of all its predictions and columns before the first evaluation. Use separate fresh destinations.

```sh
python -m pip install transformers==5.5.4 huggingface-hub==1.10.1
export STUDY_COMMIT=81fe9e55ef322a4a717513a411a13aced7319bfe
export HF_HUB_DISABLE_PROGRESS_BARS=1
for PANEL in 80107 80207
do
  PANEL=$PANEL python -u scaling/rank.py > "$PANEL.log"
  python research/score_rank.py --import "$PANEL.log" "runs/$PANEL"
done
```

The importer verifies the log digests. The scorer reads the committed files. Metadata, hints, predictions, and sums for each half are in the record. For each sample the columns file contains zlib-compressed little-endian unsigned 16-bit sorted indices, in pair, side, column order. The item file contains zlib-compressed little-endian float32 log probabilities in pair, condition (clean, left, right), question order. The JSONL export regenerates all prompts from the seeds.

[First sample](80107/) · [Replication](80207/) · [Compute estimates](../compute.json) · [Background](../references.md). The protocol was recorded in Git before launch without external registration. AI assisted design, code, execution, analysis and writing. This study is versioned separately from the AG-001 dataset DOI.
