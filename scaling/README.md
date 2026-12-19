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
