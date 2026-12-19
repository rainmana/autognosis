# Forecasting changes to a model's own weights

This is a controlled companion to the open-ended AUTOGNOSIS loop. Fixed interventions make scores comparable across checkpoints. The model forecasts consequences before any edits. The harness chooses the interventions in this arm. The original autonomous mode is in the parent directory.

## Design

- Qwen2.5 Instruct at 0.5B, 1.5B, 3B, 7B and 14B. Qwen3.5-27B is a separate comparison because architecture, generation and training also differ. The script pins the six Hub revisions.
- At each size and seed, three tasks × three depths × three multipliers yield 27 forecasts in nine matched blocks. Each task has four independent discovery probes, followed by 12 fresh evaluation prompts per depth. The three doses use the same items. Copy, addition and recall measure only the next digit.
- At 15%, 50% and 85% of network depth, scale the top 1% of MLP down-projection columns ranked by RMS input activity on the last discovery token. Compare factors 0, 0.5 and 1.25 with disjoint, uniformly random columns in the same layer. Restore every changed slice exactly and replay the baseline after all three doses.
- Ask each model twice per edit. One prompt includes the peak RMS, activity share and column norm. The other omits those numbers. Rotate the three answer letters within each block. Score the conditional probabilities over A/B/C. Save the digest of all forecasts before scoring any interventions.
- Evaluate mean change in log probability of the target digit. A shift within ±0.05 nats counts as stable. Report informed and blind accuracy, always-stable accuracy and the paired difference in multiclass Brier score. A positive difference (blind minus informed) favors access to measurements. Resample whole seed × task × depth blocks for descriptive intervals.

Evidence of useful forecasting should beat the trivial stable rule and improve on the blind forecast across repeated seeds. Treat any first crossing as exploratory. Even a clear result could reflect generic knowledge of network perturbations. A separate observer model, misleading measurements and replication on new tasks would help distinguish that from privileged self-knowledge. No consciousness inference follows from this experiment.

## Reproduce

Use a separate environment for this runner. The interactive lab uses Transformers 4. The scaling arm uses Transformers 5 for Qwen3.5. Use a CUDA GPU with enough VRAM for the selected checkpoint. For all six, the intended machine has 80 GB VRAM. Model weights are downloaded into a temporary directory and discarded after each checkpoint.

```bash
python3.12 -m venv .scale-env
source .scale-env/bin/activate
python -m pip install -r scaling/requirements.txt
AG_OUT=trials.jsonl python -u scaling/scale.py 0.5 1.5 3 7 14 27
```

Start with one checkpoint by supplying just `0.5`. The default seeds are 73, 173 and 273. Set `AG_SEEDS=73` for one grid. Use a new output file each time. Logs include compressed AGDATA records for recovery and VERIFIED lines after baseline replay. No checkpoint, service token or commercial API key belongs in the repository.

### CPU pilots, validation and analysis

The CPU arm uses the same intervention and forecast code with float32 arithmetic. Keep this separate from CUDA bfloat16 runs. The optional streaming mode loads bfloat16 checkpoint weights and converts each linear matrix for computation, retaining the three candidate output matrices in float32 for edits. This reduces peak memory at the cost of repeated conversions. It is intended for Qwen2.5 only.

```bash
python scaling/test_scale.py
python scaling/cpu.py 0.5 --out cpu-0.5.jsonl
python scaling/cpu.py 1.5 --out cpu-1.5.jsonl
python scaling/cpu.py 3 --stream --out cpu-3.jsonl
python scaling/analyze.py cpu-*.jsonl --output measurements
```

For a CUDA run pass its JSONL or raw job logs to the same analysis command. Use a fresh output directory. Never combine different precision modes in the same analysis. Tests use random tiny models, no checkpoint downloads and no scientific observations. They exercise dense and hybrid forward passes, exact tensor rollback, compressed log reconstruction, incomplete grid rejection and CPU streaming.

Each JSONL row contains the model size, seed, task, block, depth, MLP dimensions, edit multiplier, activity statistics and shuffled letter order. The probability vectors are in lower, stable, higher order. The target and control values are mean log-probability changes in nats. The three hit counts report how often the correct digit ranked first among all tokens. Full prompts are reproducible from seed, task, block and the pinned tokenizer.

## Autonomous replay and answer order

The autonomous runner asks the checkpoint to choose its own task, layer from four candidates and scale for 16 high-activity columns. It uses seed 73 and five sequential rounds of 24 evaluation examples. Each round has different probes. A short report of recent observations is returned to the model. Generated reflections are saved for interpretation and excluded from that feedback. These five decisions are dependent and the models can choose very different tests.

The post hoc order check revisits each controlled forecast with all six permutations of the answer labels. Only intervention descriptors and discovery statistics are passed to the model. The code maps probabilities back to lower, stable and higher, averages each across permutations, then takes the largest. Votes encode the winning category as 0, 1 or 2 in that same label order, with permutations in Python itertools order. It reuses the original outcomes. This is a sensitivity analysis on the same data. It supplies no new intervention trials.

Run these commands from the project root with the scaling environment active. Save the logs in plain text.

```bash
set -o pipefail
python -u scaling/scale.py | tee controlled.log
python scaling/analyze.py controlled.log --output measurements
python -u scaling/agency.py | tee agency.log
python -u scaling/orders.py measurements/trials.jsonl | tee orders.log
python scaling/audit.py controlled.log agency.log orders.log --output audited
```

The audit verifies all 18 pre-edit forecast hashes against the reconstructed forecast fields, joins the checks by size, seed, block and factor, and rejects missing rounds. The hashes test consistency with the saved log. They are not independent timestamps. Allow for numerical variation in GPU, precision, kernel and library choices.
