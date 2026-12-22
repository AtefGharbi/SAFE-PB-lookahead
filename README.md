# Look-ahead safety layer for a frozen demand-response policy

Code, trained policies and results for the paper on a rolling-horizon safety layer that keeps a learned
multi-agent pricing policy within voltage limits on the IEEE 33-bus feeder. Demand response here covers
flexible loads, electric vehicles and stationary batteries.

All results are simulated. Load and PV traces are synthetic.

## Contents

| Folder | What it holds |
|---|---|
| `safe_pb/` | Feeder, device models, environment, training, single-step layer (`safety_projection.py`), look-ahead layer (`horizon_safety.py`) |
| `config/` | Scenario parameters and their sources |
| `scripts/` | Experiments, offline replay, tables and figures |
| `tests/` | Unit tests |
| `results/repro/` | The ten trained policies (`actors_seed0..9.pt`) and training logs |
| `results/exp/` | Per-day results: one folder per controller, one file per policy |
| `results/replay/` | Offline replay labels and the offline minimum for each day |
| `results/tables/` | Tables computed from the files above |
| `figures/` | Figures used in the paper |

## Install

Python 3.12:

    pip install -r requirements.txt
    python -m pytest tests

## Rebuild the tables and figures from the saved results

    python scripts/v31_analyze.py results results/tables
    python scripts/make_figures.py results figures

## Rerun the experiments

The experiment and replay scripts skip any output file that already exists, so write to a new folder:

    python scripts/v31_experiments.py results/repro new/exp none,single,H3,H3R,H3F,H3RF 0 1 2 3 4 5 6 7 8 9
    python scripts/v31_replay.py new/exp new/replay single,H3RF
    python scripts/v31_analyze.py new new/tables
    python scripts/v31_monotonicity.py

To retrain the policies (slow):

    python scripts/v31_reproduce.py new/repro 0 1 2 3 4 5 6 7 8 9

Solve times depend on the machine.

## Controller names

| Paper | Folder in `results/exp/` |
|---|---|
| Policy only / Single-step | `none` / `single` |
| Horizon / + reserve / + fairness / Full (3 h) | `H3` / `H3R` / `H3F` / `H3RF` |
| Horizon only, 6, 12, 24 h | `H6`, `H12`, `H24` |
| Full, 6, 12, 24 h | `H6RF`, `H12RF`, `H24RF` |
| Perfect forecasts / doubled errors | suffix `_pf` / `_x2` |
| Reserve on EVs only / batteries only | `H3RF_resev` / `H3RF_resbat` |
| Reserve before slack of non-recoverable hours | `H3RF_resfirst` |
| One undivided slack sum | `H3RF_plain` |
| No slack minimisation in non-recoverable hours | `H3RF_skipbad` |
| Lighter loading, h = 3.0 and 3.5 | `load3.0_*`, `load3.5_*` |
| Lightly loaded setting | `nominal_*` |

## Where each table comes from

| Paper | File in `results/tables/` |
|---|---|
| Tables 2, 4, 5, 6, 9, 10 | `summary.csv` (per policy: `seed_metrics.csv`) |
| Table 3 | `labels.csv` |
| Table 7 | `household.csv` |
| Table 8 and the confidence intervals in Table 10 | `paired.csv` |
| Offline minimum | `day_replay.csv` |
