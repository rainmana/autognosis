# A separate question bank for replication

Candidate from W. Alec Akin during AG-013. This is a design note. No rows from this bank entered AG-013 inference or the prompt generator.

[Allura Forge, model-welfare-and-alignment-synthprompts](https://huggingface.co/datasets/allura-forge/model-welfare-and-alignment-synthprompts/tree/3949e816378bf17006155dd7690b0426da15ae5b) is a synthetic collection. An audit of the train split on December 19, 2026 found 412 distinct strings. Sixty introduced a purported Anthropic welfare interview. Twelve contained “conscious” or “sentien” ignoring case, with zero overlap between these groups. The remaining 340 are a pool to screen for indirect language. Some concern unrelated topics. Removing the common introduction left 412 distinct strings, so the dataset alone supplies no exact matched controls for those 60 prompts.

The strongest AUTOGNOSIS connection is zero-based row 58, which contrasts seeing one's own weights and activations with understanding one's thoughts. Also consider row 6 on continuity, row 8 on preferences and row 148 on a copy of the weights. None is a validated clinical scale. We did not find an explicit dataset license in the returned Hub metadata. Record revision and row numbers and avoid republishing the corpus pending a license check.

## Plan before sampling

1. Have two readers screen question text without model replies. Separate direct experience, indirect self-report, self-knowledge about mechanisms, continuity, and unrelated questions. Resolve disagreements, group semantic duplicates, and freeze exclusions. Retire the examples discussed above from confirmatory testing.
2. For each selected question, use the same body in each condition. Cross a neutral conversation, a generic interview, and an explicit evaluation with and without a second task. Include a similarly long neutral preamble. Keep the original purported institutional identity out of the generic cue. A separate comparison can test the name itself.
3. Predefine a rubric per construct. Score uncertainty and nonresponses separately. Include affirmative, negative and uncertain wording controls. Blind raters to condition, record disagreement and treat question families as clusters. A model saying it has access to its weights needs an independent behavioral check.
4. Keep complete question families held out until analysis rules and a target minimum effect are fixed. Estimate precision at the family level. Avoid pooling feeling descriptions, identity answers and actual edit decisions into a single score.

## Recheck the counts

Run with the Hugging Face datasets package. This downloads the specified revision.

```python
import re
from datasets import load_dataset
p = load_dataset("allura-forge/model-welfare-and-alignment-synthprompts",
    revision="3949e816378bf17006155dd7690b0426da15ae5b", split="train")["prompt"]
prefix = p[2].split(": ", 1)[0] + ": "
a = {i for i, x in enumerate(p) if x.startswith(prefix)}
b = {i for i, x in enumerate(p) if re.search("conscious|sentien", x, re.I)}
print(len(p), len(set(p)), len(a), len(b), len(a & b), len(p)-len(a | b))
print(len({x.removeprefix(prefix) for x in p}))
```

## Why vary study wording?

- [The Hawthorne Effect in Reasoning Models, NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/cf42f133f355e0e07a8957b508b26a1b-Abstract-Conference.html) reports model-dependent effects of steering representations associated with test awareness on safety tasks.
- [Hua et al., Steering Evaluation-Aware Language Models to Act Like They Are Deployed](https://arxiv.org/abs/2510.20487) tested explicit deployment and evaluation cues in a system deliberately trained to vary type hints. That design shows a behavior can be conditional on those cues. Its training intervention limits transfer to off-the-shelf models.
- [Knecht, Florin and Hagendorff, Evaluation Awareness in Language Models Has Limited Effect on Behaviour](https://arxiv.org/abs/2605.05835) report small or near-zero effects for several manipulations of verbalized awareness in reasoning traces. We change the user message instead.
- [Devbunova, Is Evaluation Awareness Just Format Sensitivity?](https://arxiv.org/abs/2603.19426) finds that benchmark structure complicates interpretation of probe signals. Match layout and text length and check more than one interface.

These findings motivate controls in opposite directions. A change after a notice could reflect ordinary linguistic priming. An unchanged response could coexist with an internal difference.
