# Bidirectional reference integration

The directory `third_party/bidirectional_reference/` contains the core source
from the supplied `deng25.zip` bidirectional experiment:

- full recurrent episode replay;
- delayed one-step DIAL messages;
- none / production-to-distributor / distributor-to-production / bidirectional
  channel masks;
- common generated market traces for paired comparisons;
- message permutation interventions and action-change diagnostics;
- seed-level paired summaries.

It is intentionally kept as a separate benchmark. Its environment has two
distributor capacities `(3, 10)`, 10-day training windows, and a 30-day
continuation experiment. It is not the three-distributor HPB/MPB/LPB paper
replication and its two-distributor welfare formula must not be used for
Table 1 in the main experiment.

## Running the reference benchmark

From the repository root:

```powershell
.\examples\run_bidirectional_reference.ps1
```

For the supplied benchmark's full experiment, run from the reference folder:

```powershell
cd third_party/bidirectional_reference
python train.py --scene Fluctuating --seeds 42 43 44 45 46 47 48 49
python train.py --monthly --scene Fluctuating --seeds 42 43 44 45 46 47 48 49
python compare.py --monthly
```

The reference report honestly distinguishes the pre-specified 10-day-to-30-
day test from the additional monthly continuation. The latter changes the
training budget and optimizer settings, so it is supplementary evidence, not
a strict reproduction result.

## What is reused by the main three-distributor study

The main study may reuse the reference design for complete sequence replay,
common random-number evaluation, four communication ablations, and message
intervention. The HPB/MPB/LPB environment, three-action counterfactuals, and
the paper's welfare calculation remain in `src/` and are not replaced by this
two-distributor benchmark.
