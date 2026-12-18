# Reproduction protocol

## Smoke test

```powershell
python src/run_v23.py --seed 11 --model dial idqn --episodes 3 --evaluations 5 --refresh --action-warmup 10 --calibration-config configs/v31_candidate_D.json --output outputs/v31_smoke
```

## Formal run

Use the same seeds, model list, training budget, evaluation streams, and
configuration for IDQN and DIAL. Do not select a checkpoint using the test
results. Store the configuration and seed in the output metadata.

## Diagnostics

Run the environment/action audit before training. Then report selection
counts, coverage, switching rate, Jain fairness, Table 1 welfare, Q versus
multi-step counterfactual consistency, and normal/zero/shuffled-message
interventions.

## Interpretation

The repository reproduces the paper-inspired mechanisms and workflow. It does
not claim 1:1 numerical reproduction because the authors' raw data and all
training parameters were not publicly available. `v31_candidate_D.json` is a
calibrated synthetic configuration and must not be described as the authors'
original parameterization.
