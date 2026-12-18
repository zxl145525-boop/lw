# Reproduction package for Deng et al. (2025)

## Scope and provenance

This repository is a paper-inspired reproduction. It implements the reported
IDQN/DIAL, C-RNN/GRU, differentiable communication, lower-level distributor
heuristics, training workflow, and evaluation diagnostics. The authors'
original transaction data and complete source code are not included; the
fallback is synthetic and explicitly marked in the outputs. Numerical
identity with the paper is therefore not claimed.

`configs/v31_candidate_D.json` is a calibrated synthetic candidate for action
coverage diagnostics. It must not be described as the authors' original
configuration or data.

## Reproducibility files

- `src/`: training, evaluation, diagnostics, and tests.
- `configs/`: strict, calibrated, and ablation configurations.
- `docs/reproduction_protocol.md`: controlled run protocol.
- `docs/limitations.md`: known limits and interpretation rules.
- `data/README.md`: data provenance and licensing policy.
- `outputs/README.md`: generated-artifact policy.

## Quick check

```powershell
.\examples\run_smoke_test.ps1
```

The smoke test is only a pipeline check, not evidence of paper-level results.

Latest controlled repair: [V23 recurrent replay and collapse diagnostics](V23.md).
Run `python src/run_v23.py` from this directory for the new training path.
The V23 synthetic-data experiment does not establish exact reproduction of the paper's results.

This package implements the model described in **“Collaborative production control and distributor selection via multi-agent reinforcement learning with differentiable communication”** (Expert Systems With Applications 282, 127539).

The implementation follows the paper's equations and settings:

- POMDP with a production agent Γ and a distributor-selection agent Λ.
- 30-day horizon, 480 one-minute lower-level steps per day, 50 customers on a 10×10 grid.
- Production actions `[0.0, 0.1, ..., 1.0]` and distributor actions `{HPB, MPB, LPB}`.
- Two-layer GRU (128, 64), learning rate `1e-4`, ε-greedy with ε=`0.95` and 10% decay per epoch.
- Differentiable communication (DIAL-style) for the C-RNN model and an IDQN/no-communication baseline.
- Lower-level HPB/MPB/LPB execution by GA/ACO/TS, respectively.
- Exponential holding cost, early-termination opportunity cost, and Jain fairness index.

The paper states that its one-month steel transaction data are available on request, so the repository includes a clearly marked synthetic-data fallback. The fallback is now calibrated from the authors' related steel-production study: Inner Mongolia steel market, August-like 30-day price series, a mid-month price surge, approximately 10% market-series variation, 50 customers on a 10x10 grid, customer volume groups, and inactive buyers. This is a calibrated proxy, not the authors' original file. To reproduce the paper's exact numerical figures, pass the authors' transaction data through `--data`.

The default is the strict-paper configuration: HPB/MPB/LPB differ only through the published GA/RealTimeACO/Tabu Search routing heuristics. The optional `--calibrated-proxy` mode adds a synthetic capability curve for sensitivity analysis and must not be reported as the original paper's experiment.
The strict Tabu Search implementation follows Algorithm 5's reachable-customer and nearest-candidate logic; it does not initialize from the highest-demand customers.

## Run

```powershell
python .\src\reproduce_deng2025.py --mode train --episodes 100 --seed 7 --communication
python .\src\reproduce_deng2025.py --mode evaluate --checkpoint outputs\c_rnn.pt --seed 7
# Run the complete communication/no-communication comparison and save all
# machine-readable metrics to outputs\full_reproduction_results.json
python .\src\reproduce_deng2025.py --mode full --episodes 100 --eval-episodes 30 --seed 7
```

Evaluation now reports per-30-day-run Jain fairness statistics and Static/Random baselines, matching the comparison protocol used for Fig. 11. It does not pool all validation runs into one count before calculating Jain's index.
It also records daily production, sales, inventory, opportunity cost, and reward series in `outputs\evaluation_results.json`; the `full` mode runs both communication settings and the seven Market-I/Market-II welfare scenarios.

Use `--no-communication` for the IDQN-style benchmark. The default run uses the paper's 30×480 setting; `--fast` is available for a short smoke test.

Reward-training switches (see REPRODUCTION_NOTES.md "Reward-training correction"):
- `--global-reward` (default): both agents use R_gamma+R_lambda as the TD target, per paper sec.5.3.
- `--local-reward`: documented ablation restoring the old per-agent local targets.
- `--message-direction bidirectional|gamma_to_lambda`: the implementation defaults to bidirectional messages; gamma_to_lambda is a one-way ablation. See the paper's text and figures together when assessing this interpretation.
- `--slow-epsilon`: calibration proxy (1.0 -> 0.05, decay 0.995); strict default follows the paper (0.95, 0.90).

Post-processing produced by the full run:
```powershell
python .\src\plot_figures.py          # Fig.7-14, PNG + SVG in outputs\figures
python .\src\compare_to_paper.py      # outputs\paper_comparison.md (Table 1 audit)
python .\src\run_multiseed.py --seeds 7,11,13 --episodes 100 --eval-episodes 30
python .\src\run_joint_action_audit.py --episodes 3 --market both
```
`outputs\diagnostics.json` records message-gradient norms, hidden-state resets, per-episode action counts, zero-selection flags, and Q-value statistics. All unfamiliar parameters are labelled [P]/[F]/[X]/[C] in REPRODUCTION_NOTES.md.

## Diagnostic and calibration switches (not part of the paper result)

Calibration switches below are forced off in `--run-mode strict`. The strict mode does include the paper-faithful TD corrections: Eq. (32) uses MSE, sequence replay uses the same objective as online DIAL, and the target recurrent input uses the current action as the previous-action feature. The earlier strict outputs remain available as archived baselines.

```powershell
# Collapse attribution: which distributor wins the counterfactual reward?
python .\src\run_parity_experiment.py --episodes 10 --eval-episodes 5 --seeds 7,11,13
# TD loss / reward scale / update-budget effects on the comparison
python .\src\run_td_scale_experiment.py --episodes 10 --eval-episodes 5 --seeds 7,11,13
# DIAL vs IDQN with a MATCHED optimiser-step budget
python .\src\run_matched_budget_experiment.py --episodes 10 --eval-episodes 5 --seeds 7,11,13
# DIAL information-value and channel-causality probes
python .\src\run_communication_probe.py --episodes 12 --eval-episodes 6 --seeds 7,11,13
python .\src\run_dial_probe.py --episodes 10 --eval-episodes 5 --seeds 7,11,13
# Layered intervention matrix for the distributor-selection collapse
python .\src\run_collapse_intervention_matrix.py --episodes 10 --eval-episodes 4 --seeds 7,11,13
# ... or a single layer, e.g. the state-dependent capability conditions
python .\src\run_collapse_intervention_matrix.py --conditions C6_capability_local,C7_capability_global --seeds 7,11,13
# Controlled test: does the channel have causal value WHEN the task needs it?
python .\src\run_information_dependency_check.py --episodes 12 --eval-episodes 5 --seeds 7,11,13
```

| Switch | Meaning |
| --- | --- |
| `--td-loss smooth_l1\|mse` | TD loss of the DIAL branch. Strict defaults to MSE because Eq. (32) is a squared TD error; SmoothL1/Huber is an ablation. |
| `--reward-scale <s>` | Scales the **TD target only** (reported rewards stay unscaled). `0.005` brings the daily reward of O(150–200) into Huber's quadratic regime. |
| `--dial-replay-steps-per-episode <n>` | Off-policy sequence-replay optimiser steps per episode. IDQN performs one step per environment step; the DIAL branch used to perform one per episode, so with Adam the DIAL network advanced ~30× slower. |
| `--matched-budget` | Diagnostic/calibrated shortcut that sets DIAL replay updates per episode to the number of environment decisions. Strict mode keeps its paper-reference setting. |
| `--replay-target-consistency` | Explicitly enables the DIAL sequence-replay objective consistency check. Strict enables it by default; calibrated runs can disable it only for an ablation. |
| `--dial-burn-in <n>` | Rebuilds GRU/message history for `n` transitions before a sampled sequence contributes TD loss. Diagnostic/calibrated only because the paper does not publish a burn-in length. |
| `--td-target-prev-action` | Feeds the target network the action actually taken in the current step when valuing the next state (the IDQN baseline used a one-step-stale previous action). |
| `--td-loss-idqn smooth_l1\|mse` | TD loss of the IDQN branch (default `mse` = frozen behaviour). |
| `--distributor-parity off\|parity` | `parity` equalises the deployment overhead κ_k·a_k and measures the opportunity cost from unmet demand instead of route completion time, so that no distributor dominates. Calibration of unpublished parameters. |
| `--private-obs-mode shared\|paper_perspective\|complementary` | Observation sharing mode; `complementary` is a labelled proxy that makes the channel informative by construction. |
| `--message-ablation none\|zero\|shuffle\|detach`, `--message-intervention ...` | Channel ablation and evaluation-time counterfactuals. |
| `--exploration-mode independent\|joint\|coordinated`, `--exploration-temperature`, `--selection-entropy-bonus` | Exploration and entropy interventions for the collapse. |
| `--capability-signal demand\|inventory` | `inventory` makes the cheapest distributor depend on I_{k-1}, which Gamma sees cleanly and Lambda only noisily — a labelled proxy that CREATES an information dependency for the channel to satisfy. Default `demand`, forced to `demand` in strict. NOT a paper result. |

The full root-cause chain (reward structure → optimisation → task coupling) and
the recommended command set are in `outputs\dial_collapse_rootcause_report.md`;
the raw matrix is in `outputs\collapse_intervention_matrix_report.md`.

## Data format

CSV columns accepted by `--data`: `customer_id`, `x`, `y`, `demand_mean`, and optionally `demand_std`. If no file is supplied, customer positions, demand profiles, and prices are generated by the documented fallback mechanism.

