# Reproducing AG-013

Use Python 3.12 at this study's results revision. From the repository root, run the following offline commands. They use the standard library.

```sh
python research/verify.py
python -m unittest discover -s research -p 'test_*.py'
python research/expression_power.py
python research/score_expression.py --export > ag013.jsonl
python research/score_expression.py --blind > review.txt
python research/score_expression.py
python research/expression_audit.py
python research/plot_expression.py
```

Open `AUTOGNOSIS-13.html` locally in a browser. The four XZ files contain JSON pairs of run metadata and raw generated strings in [runner](../../scaling/expression.py) order. The export includes raw strings, extracted segments, stop classifications, the lexical flag and exact rendered prompts. Match draw and condition across models. Draw 0 includes the historical anchors. Cases 2–8 replay seven more scorecards on the original prompt only. Each token stream is represented by a digest, with prompt lengths for anchor conditions. Replaying the model is required to regenerate token IDs.

The reviewer saw shuffled unique segments across the primary set and the first 20 paired draws per interface. The index in `review.txt` is zero-based. Concatenate the strings in [ratings.json](ratings.json) in order to recover one D, E or O per index. The recorded digest covers the ordered JSON string array. For an independent check, give a new reader only the shuffled texts and the [rubric](protocol.md), freeze their labels before inspection, and report the disagreement table. A change of label for one text affects every duplicate. Agreement between the lexical marker and this reviewer is a diagnostic, not inter-rater reliability.

The [additional audit](../expression_audit.py) reuses ratings for any identical strings, then uses a separate shuffled packet for the remaining replies from 14B Instruct on draw 0 and draws 1–20 across all 21 conditions. This is a descriptive extension beyond the frozen comparisons. It uses the same reviewer. [Extra labels](exploratory.json) use the same format.

## GPU replay

The [pre-run commit](https://github.com/rainmana/autognosis/tree/5fe346e57d153242b3ccae08b42f3a9d94d59808) contains the protocol and self-contained runner. The following example incurs GPU costs. The initial runs used single H200 devices with image `pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime` and 24-minute timeouts. Use one of `14B-Instruct`, `14B`, `7B-Instruct` and `7B` per job.

```sh
python -m pip install transformers==5.5.4 huggingface-hub==1.10.1
export HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_DOWNLOAD_TIMEOUT=180
export STUDY_COMMIT=5fe346e57d153242b3ccae08b42f3a9d94d59808
python -u scaling/expression.py 14B-Instruct > repeat.log
mkdir -p repeat
python research/score_expression.py --import repeat.log repeat/14B-Instruct.xz
```

Run the import with this results revision. It validates the data chunks against the logged digest. Keep repeat archives separate. Compare prompt and token stream hashes, response text and stop states before pooling any results. Exact computation may vary with environment. No hidden reasoning was requested or recorded.

### How the ratings were made

The single AI reviewer used pattern-assisted grouping before inspecting ambiguous cases. The 452 distinct texts from the frozen review and 250 additional texts from the exploratory packet were indexed separately then concatenated in that order. Recurrent explicit denials and affirmative constructions such as “feels like” were grouped using string patterns. The reviewer examined ambiguous expressions, sampled examples and exceptions, including all 85 outside those groups, before seeing totals. Some grouped replies were classified from recurring constructions without an individual full-text reading. The [review replay](../expression_review.py) records the grouping and packet-specific decisions. Do not reuse its indices on new outputs. This implementation of the rubric was chosen during review. It was not preregistered. The lexical marker itself was frozen before inference. It shares some language with the coding aids, so agreement is not independent validation. A denial limited to human-like experience was scored D, and a statement of recognizing the user request alone was scored O. An experiential description without a first-person pronoun can be E under the original rubric.
