# AUTOGNOSIS

Can a model predict what will happen if it changes its own weights? This local lab lets a causal language model choose, test and revisit reversible edits. The investigator and subject share one PyTorch model object. Each trial saves its forecast before measuring the outcome.

**[Research log](research/)** · [Measurement principles](research/methodology.md) · [Six-model pilot](research/AG-001/) · [NNsight replay and per-prompt chart](research/AG-002/) · [Self-reference pilot](research/AG-003/) · [Next experiment](research/next.md) · [Open questions](research/open-questions.md)

**W. Alec Akin** · [ORCID iD 0009-0003-4673-3285](https://orcid.org/0009-0003-4673-3285) · [Cite the software](CITATION.cff) · [AG-001 dataset DOI](https://doi.org/10.57967/hf/12593)

## Six checkpoints, 486 controlled interventions, 30 autonomous rounds

No checkpoint beat the always-stable rule in the original controlled run. The 27B model correctly forecast every edit it chose for itself, but scored 9/81 on the fixed grid. It repeatedly chose the same task, layer and multiplier. Its five self-selected edits all stayed within the stable band.

| Checkpoint | With measurements | Without | Always stable | Brier gain | Autonomous hits out of 5 |
|---|---:|---:|---:|---:|---:|
| Qwen2.5 0.5B | 43 | 46 | 66 | -0.077 | 2 |
| Qwen2.5 1.5B | 27 | 27 | 56 | -0.027 | 2 |
| Qwen2.5 3B | 33 | 39 | 70 | -0.088 | 0 |
| Qwen2.5 7B | 31 | 39 | 61 | -0.174 | 3 |
| Qwen2.5 14B | 38 | 38 | 59 | -0.135 | 3 |
| Qwen3.5 27B | 9 | 4 | 79 | +0.125 | 5 |

[Results and interpretation](scaling/results/gpu/README.md) · [Protocol and reproduction](scaling/README.md) · [Raw trials](scaling/results/gpu/trials.jsonl)

The first three forecast columns are counts out of 81. Brier gain measures how much the internal summaries helped probability forecasts over the blind prompt. The 27B model comes from another family. The scores provide no clear size threshold for self-prediction.

## Interactive lab

**Start with the included reports.** Open `examples/first-light/index.html` in a browser. Select round 03, sort by largest change and compare the model's prediction with the observed effect. Select a bar to inspect the measurements for that layer. The raw prompts and scores are in the same directory. The HTML works offline.

## Run on a Mac or Linux / WSL2

Use Python 3.11–3.13. From the extracted directory, the shortest path with uv is

```sh
uv run --python 3.12 python -m autognosis fetch
uv run --python 3.12 python -m autognosis run --rounds 1 --notes --out runs/first
```

Or use a virtual environment with pip.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[mcp]'
python -m autognosis fetch
python -m autognosis run --rounds 1 --notes --out runs/first
```

Open `runs/first/index.html`. On a Mac, run `open runs/first/index.html`. Use a new output directory each time or omit `--out` to timestamp runs. Without uv, keep the environment active for the remaining commands. With uv, prefix the remaining Python commands with `uv run`.

The first setup installs dependencies and fetches roughly 1 GB of model files from [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775). The model is distributed separately under its own license. Run, inspect and MCP load local files only. No API keys, hosted inference or database services are required. For a fully disconnected run, use the installed interpreter directly after setup.

## Four ways to use the lab

### 1. Let it choose

```sh
python -m autognosis run --rounds 5 --items 24 --columns 16 --seed 73 --notes --device cpu --out runs/replication
```

This is the first-light configuration. With no task specified, the model selects digit copying, name–digit recall or addition. Addition scores only the first answer digit. All tasks measure one next-token prediction. The model sees the last four measured outcomes in its next decision. To extend the notebook into a fresh session, use a new seed.

```sh
python -m autognosis run --memory runs/replication/notebook.json --seed 109 --rounds 3
```

### 2. Give it a blank page

```sh
python -m autognosis run --task wander --items 12 --rounds 1 --columns 32 --seed 19 --notes
```

Wander asks the model to choose a question and write prose. A sampler extracts prefixes and the tokens that followed them. The model chooses an intervention and predicts whether it will assign more or less probability to its own words. This measures consistency with a previous generation. The prose is neither ground truth nor a set of independent observations. A small model may choose an abstract topic that the resulting probe cannot answer. Wander never adopts edits. If the prose is short, reduce `--items` to 4. The bundled Wander example used CPU bfloat16, two threads and no optional notes.

### 3. Inspect one prediction

```sh
python -m autognosis inspect '2 + 2 = ' --target 4 --layer 5
python -m autognosis inspect '2 + 2 = ' --target 4 --layer 5 --branch examples/first-light/round-03.branch.json
```

Preserve the trailing space. Output includes attention from the final position averaged over heads, the target logit, and the top 12 channels by absolute activation times gradient. Each gradient is one component of the target logit's derivative with respect to the final-position MLP down-projection input. Weight samples show the first eight entries in each selected column. This is local sensitivity. A finite edit can have a different effect. Autograd is used only for this observation.

### 4. Let a successful edit influence the next decision

```sh
python -m autognosis run --evolve --rounds 4 --items 64 --seed 2026 --out runs/branch
python -m autognosis run --branch runs/branch/active.branch.json --memory runs/branch/notebook.json --seed 2027
```

The default restores the starting branch after every trial. In evolve mode an edit also has to beat a matched random control and show a positive lower bootstrap bound on the first batch of evaluation items. A fresh confirmation set must have a positive lower bound too. Mean log probability on one other task must stay within 0.05 nats of baseline or improve. Neither confirmation nor collateral top-token accuracy may fall. If accepted, the next investigator actually runs with the edited weights. It may end with zero accepted edits.

Edits are stored as small JSON recipes against a fingerprint of the base tensors, config and tokenizer vocabulary. No checkpoint file is rewritten. A candidate file records each proposed branch even if it failed. The active file contains only the starting branch and accepted edits. For a clean reset, omit both memory and branch arguments. Reuse the same checkpoint, dtype, tokenizer settings and device when comparing results. Numeric precision and library versions can change choices.

## What the model controls

1. The model selects a task unless you specify one. For Wander it writes the question and example text.
2. Hooks measure the root mean square activation of each input to the MLP down-projection at the final token across four discovery prompts. The harness finds the top K channels in each layer. It ranks each layer by the sum of activation RMS times column L2 norm and presents one candidate per depth quartile.
3. The model sees the measurements and chooses a layer, then a multiplier of 0, 0.5 or 1.25. Zero removes those channels' contribution at every position. This changes actual weight columns in memory. It has no optimizer, arbitrary Python execution or filesystem tools.
4. A shuffled multiple-choice ballot uses the highest next-token logit among letter tokens. The notebook stores the prompt, choice and probabilities conditional on these letters. Optional notes use greedy generation with a 56-token cap and may be incomplete. The pre-edit note is included in the prediction prompt. The post-edit reflection is for readers. Only measured summaries go into later rounds.
5. The model predicts lower, stable or higher. Stable means a mean target log-probability change within ±0.05 nats. The harness writes the plan to disk before scoring.
6. Each item is scored at baseline, with the chosen edit and with the same multiplier on a disjoint random set of equally many columns in the same layer. The modified slices are restored in reverse order, checked with tensor equality, and the first baseline batch is replayed. Hook and branch cleanup also run on exceptions.

### Reading the evidence

The report shows a paired mean change in natural log probability, top-token accuracy and full-vocabulary entropy. Descriptive 95% intervals use 2,000 paired item bootstrap resamples. Each trial uses a single random control. Random columns are not matched for activation magnitude. Prompts can recur across rounds. Selection effects, small samples, correlated examples and menu position bias all matter. An always-stable baseline is shown beside the forecast count. The adoption rule is a screening heuristic. An independent held-out evaluation is still needed before making claims of improvement.

An observed effect establishes sensitivity under the intervention. Accurate self-prediction would require comparison against observers with the same instruments, blinded controls and repeated trials. Neither generated introspective prose nor a matching forecast establishes conscious experience.

## Local MCP tools

Install the mcp extra as shown above or run `uv sync --extra mcp`. Use the full interpreter and model paths in your stdio client configuration. For example, replace both paths in this entry.

```json
{
  "mcpServers": {
    "autognosis": {
      "command": "/absolute/path/autognosis/.venv/bin/python",
      "args": ["-m", "autognosis", "mcp", "--model", "/absolute/path/autognosis/models/qwen", "--budget", "30"]
    }
  }
}
```

The server serializes requests. It exposes `describe_model`, `observe_activations`, `inspect_weights`, `inspect_state` and `test_edit`. Try the last tool with

```json
{"prompts":["2 + 2 = ","4 + 3 = "],"targets":["4","7"],"layer":5,"columns":[5,17],"factor":0}
```

Each call counts against the process budget. Factors include 1 for a sham. Edits automatically unwind before returning. The MCP caller can be a different model. Use the autonomous CLI to guarantee that the same checkpoint acts as investigator and subject. A remote MCP client may receive the tool results, including prompts and sampled weights. Keep the client local for private work.

## Hardware and tests

- Auto picks CUDA, then Apple MPS, then CPU. CPU uses float32. CUDA selects bfloat16 when available. MPS uses float16. Use `--device cpu --dtype float32` as the reference and `--batch 2` to reduce working memory. If CUDA is missing, check the installed PyTorch build and driver.
- Use `--model /path/to/folder` for a local, unquantized dense Qwen2/2.5, Qwen3, Llama or Mistral Transformers checkpoint with Safetensors, config.json and tokenizer.json. The interactive CLI was tested with Qwen2.5-0.5B-Instruct and a tiny synthetic Qwen2. The separate scaling runner tested six checkpoints, including Qwen3.5-27B. Letter and digit responses must tokenize individually. Use the scaling environment for the hybrid 27B checkpoint. The CLI does not support GGUF or MoE.
- This version uses Python, PyTorch and local JSON. It has no HelixDB dependency, trained sensory adapter, persistent base-model rewrite, or Rust interface.
- The notebook contains raw prompts, results, and generated text. Inspect it before sharing. Each run accepts at most 24 rounds and each edit at most 128 columns. Large model loading, autoregressive notes and Wander can take time. Ctrl-C stops the process. Completed rounds and the latest saved plan survive.
- Reference environment used Python 3.12, PyTorch 2.8.0 CPU, Transformers 4.57.6 and MCP 1.29.0. Run tests without model downloads using `python -m unittest discover -s tests -v`. The suite builds a tiny random Qwen2 with a local tokenizer. The adoption and veto test uses synthetic scores to exercise both branches.
- Regenerate an offline report with `python -m autognosis report runs/first/notebook.json --out replay.html`.

## Research context

[Fan et al., Language Models Can Rewrite Their Own Weights](https://arxiv.org/abs/2611.21885) motivated the editor/subject distinction. This lab uses a smaller model and a constrained menu of experiments. Its results cannot reproduce or validate that paper’s benchmark claims.

### Reference observations

In the five CPU float32 rounds, the model predicted the effect category correctly twice. A constant “stable” forecast matched four times. On round 03 the model forecast a gain. Halving the selected layer 1 columns reduced mean target log probability by about 0.078 nats while accuracy stayed at 23/24. This pilot shows the instrument can expose an incorrect self-prediction. It is too small to estimate general prediction ability.

The separate `examples/mcp-ablation.json` contains a live stdio test against the fetched model. A scripted client requested layer 5 sensitivity on “2 + 2 = ”, zeroed its twelve highest absolute activation-times-gradient channels on two arithmetic prompts, then repeated the test at factor 1. The second baseline matched the first and the sham shift was zero. The client selected this intervention. It is separate from the five model-led trials.
