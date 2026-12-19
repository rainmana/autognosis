# AUTOGNOSIS references and study provenance

Checked 19 December 2026. [BibTeX](references.bib) · [Study log](README.md) · [Open questions](open-questions.md)

Dates below are first arXiv deposit years. We cite the arXiv records to identify the versions consulted. A listing here implies neither formal peer review nor replication by AUTOGNOSIS. The prompt design and evaluation references were assembled during AG-006. When applied to earlier work, they provide retrospective context.

## Self-prediction, editing and interventions

- Fan et al. (2026). [Language Models Can Rewrite Their Own Weights](https://arxiv.org/abs/2611.21885). Motivates separating the model choosing an edit from the model receiving it. Our constrained edits use a different protocol.
- Binder et al. (2024). [Looking Inward: Language Models Can Learn About Themselves by Introspection](https://arxiv.org/abs/2410.13787). Motivates comparing self-prediction with another observer given the same information. Training and task differences matter.
- Lindsey (2026). [Emergent Introspective Awareness in Large Language Models](https://arxiv.org/abs/2601.01828). Tests reports about internal states under interventions. The approach motivates perturbed and unperturbed controls.
- Zhang and Nanda (2023). [Towards Best Practices of Activation Patching in Language Models: Metrics and Methods](https://arxiv.org/abs/2309.16042). Informs metric selection and sensitivity checks for activation interventions in AG-002 and follow-ups.
- Arditi et al. (2024). [Refusal in Language Models Is Mediated by a Single Direction](https://arxiv.org/abs/2406.11717). Context for OQ-01. Refusal mechanisms alone do not establish why a model misses a forecasting task.
- Fiotto-Kaufman et al. (2024). [NNsight and NDIF: Democratizing Access to Open-Weight Foundation Model Internals](https://arxiv.org/abs/2407.14561). AG-002 used NNsight locally for tracing. The study did not use a remote NDIF model.
- Wu et al. (2024). [pyvene: A Library for Understanding and Improving PyTorch Models via Interventions](https://arxiv.org/abs/2403.07809). Candidate tool for future interchange interventions. No study here depends on pyvene.

## Prompts, decisions and evaluation awareness

- Zheng et al. (2023). [Large Language Models Are Not Robust Multiple Choice Selectors](https://arxiv.org/abs/2309.03882). Supports the decision to test all label orders across studies.
- Wang et al. (2024). ["My Answer is C": First-Token Probabilities Do Not Match Text Answers in Instruction-Tuned Language Models](https://arxiv.org/abs/2402.14499). Motivates separating first-token letter scores from the text a model actually produces in AG-006.
- Laban et al. (2025). [LLMs Get Lost In Multi-Turn Conversation](https://arxiv.org/abs/2505.06120). Motivates comparing identical information in a transcript and in a single prompt. Their tasks differ from ours.
- Wei et al. (2022). [Chain-of-Thought Prompting Elicits Reasoning in Large Language Models](https://arxiv.org/abs/2201.11903). Background for varying the response elicited before the decision. A short justification is a different intervention from their worked reasoning examples.
- Turpin et al. (2023). [Language Models Don't Always Say What They Think: Unfaithful Explanations in Chain-of-Thought Prompting](https://arxiv.org/abs/2305.04388). Motivates treating written justifications as outputs to test. They can miss influences on the answer.
- Sharma et al. (2023). [Towards Understanding Sycophancy in Language Models](https://arxiv.org/abs/2310.13548). Motivates controlling for social agreement when supplying inaccurate performance feedback.
- Needham et al. (2025). [Large Language Models Often Know When They Are Being Evaluated](https://arxiv.org/abs/2505.23836). Separates the ability to classify an evaluation transcript from the effect of the evaluation cue on behavior.
- Knecht et al. (2026). [Evaluation Awareness in Language Models Has Limited Effect on Behaviour](https://arxiv.org/abs/2605.05835). Counterevidence to strong generalizations about behavioral effects of expressed evaluation awareness. Their interventions differ from an explicit disclosure.
- Heidari et al. (2026). [Evaluation Awareness in Language Models: Representation, Verbalization, and Control](https://arxiv.org/abs/2608.21766). Connects representations, verbal reports and causal effects of evaluation cues. Motivates keeping these outcomes separate.
- Anthropic (2026). [Eval awareness in Claude Opus 4.6’s BrowseComp performance](https://www.anthropic.com/research/eval-awareness-browsecomp). A technical report of particular tool-enabled incidents. It does not estimate an effect in our local models.

## Checkpoints and software

- Qwen (2024). [Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115). Background on the model family. Use the immutable model revisions in each study for reproduction.
- [AG-001 model IDs and revisions](../scaling/scale.py) cover Qwen2.5 Instruct and [Qwen3.5-27B](https://huggingface.co/Qwen/Qwen3.5-27B/tree/81a287ca484a5e71148f5beb7f367bb5286d70f9). The Qwen2.5 report does not cover the 27B comparison.
- [OLMo 2 stage table](https://huggingface.co/allenai/OLMo-2-1124-7B-SFT) is a candidate source for OQ-01. No OLMo results have been collected.
- [PyTorch](https://pytorch.org/), [Transformers](https://github.com/huggingface/transformers) and [NNsight](https://github.com/ndif-team/nnsight) are versioned in the study files. [nnterp](https://github.com/ndif-team/nnterp), [pyvene](https://github.com/stanfordnlp/pyvene), [Baukit](https://github.com/davidbau/baukit), [SAELens](https://github.com/decoderesearch/SAELens) and [Neuronpedia](https://docs.neuronpedia.org/) were considered as future instrumentation.
- [Paired power analysis](power.md) includes its statistical reference. The [research checklist](https://neurips.cc/public/guides/PaperChecklist) informed the log template.
- Akin, W. Alec (2026). [autognosis, revision 02d391c](https://doi.org/10.57967/hf/12593). Hugging Face dataset, AG-001. Later studies are versioned separately in the GitHub log.

## Statistical design and reporting

- [SciPy binomtest](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html). Independent numerical check of the exact binomial test and confidence interval in AG-008. The primary scoring code uses Python's standard library. Planning examples use [SciPy's binomial distribution](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binom.html).
- [American Statistical Association statement on statistical significance and p-values](https://www.amstat.org/asa/files/pdfs/p-valuestatement.pdf) (2016). Background on distinguishing statistical evidence, effect magnitude and practical importance.
- [NeurIPS checklist, sections 7 and 8](https://neurips.cc/public/guides/PaperChecklist). Reporting guidance for uncertainty, assumptions, sources of variability and compute.

## Prompt factors, confidence and revision

[AG-009 methodological notes](context-methods.md#translating-research-into-tasks) map the papers, item banks and explicit limitations to each proposed measurement. [MCW v0.2](https://github.com/rainmana/mcw-framework/tree/8365d220f2676f248c934e20f23e427e01cf3ce8) supplies hypotheses. It is an exploratory framework, with empirical claims at L0–L1. The model-only experiments do not validate its human–AI coordination construct.
