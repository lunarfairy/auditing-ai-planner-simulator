# Auditing the behavioural simulator behind an AI social planner across seven planner regimes

Code, reconstructed analysis panel, estimation outputs, summary tables, and figure source data for auditing the behavioural simulator of an AI social planner across seven network-rewiring regimes (1,384 participants, 87 groups).

## Repository layout

- `code/`
  - `reconstruct.py`: rebuilds `data/panel.npz` from the six raw CSV files of McKee et al. (2023) and writes reconstruction checks (`results/reconstruction_audit.json`, `results/payoff_anomalies.csv`, `results/capital_constrained.csv`).
  - `models.py`: feature construction, 26 cooperation models (PyTorch, float64), pseudo-adaptive Gauss–Hermite marginal likelihood (40 nodes, 3 re-centrings), and latent-class likelihoods.
  - `likelihood_numpy.py`: independent NumPy (non-adaptive 200-node Gauss–Hermite) verification of 10 core continuous-disposition models (`results/numpy_check.log`).
  - `sim.py`: closed-loop and fixed-network simulators (exact published rule-based planners, GraphNet surrogates, capital feasibility rule, dropout/imitation bots, baseline-trained tie-acceptance model).
  - `si_planner_tables.json`: recommendation probability tables transcribed from McKee et al. (2023) Supplementary Tables 7–10.
  - `run_all.py`: end-to-end estimation, out-of-regime transfer, invariance testing, bootstrap, model recovery, closed-loop simulation, and channel-neutralization pipeline.
  - `make_tables.py`: aggregates `results/*.json` and `data/panel.npz` into `tables/*.csv` and `tables/paper_numbers.json`.
  - `make_tokens.py`: generates formatted summary tokens (`tables/tokens.json`) from `tables/`.
  - `make_figures.py`: renders `Fig1`–`Fig4` (manuscript Figures 2–5) and `ExtendedDataFig1`–`ExtendedDataFig4` (Extended Data Figs. 1–4) as PDF/PNG alongside panel-level CSVs (`source_data/`).
- `data/panel.npz`: reconstructed numeric panel (G = 87 groups, T = 15 rounds, N = 16 players; see data dictionary below).
- `results/`: outputs of every estimation and simulation stage (`*.json`, `payoff_anomalies.csv`, `capital_constrained.csv`, `numpy_check.log`).
- `tables/`: main and Extended Data summary tables (`*.csv`), `paper_numbers.json`, `tokens.json`, `network_calibration.json`, and `state_support_prev_defectors.json`.
- `source_data/`: panel-level CSV source data (`Fig1a.csv`–`EDFig4.csv`).
- `CHECKSUMS.sha256`: SHA-256 checksums of repository files.

## Environment

Python 3.11+ (CPU only; no GPU required). Tested with Python 3.11, NumPy 2.4.6, SciPy 1.17.1, pandas 3.1.2, Matplotlib 3.11.2, and PyTorch 2.16.0.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Quick reproduction (tables, tokens, figures, and likelihood check)

Using the included `data/panel.npz` and `results/`:

```bash
python code/likelihood_numpy.py results/fits_full.json
python code/make_tables.py results tables
python code/make_tokens.py tables
python code/make_figures.py results tables figures
```

`make_figures.py` writes vector PDF and 300-dpi PNG files (`Fig1`–`Fig4`, `ExtendedDataFig1`–`ExtendedDataFig4`) plus `figures/source_data/*.csv`.

**Manuscript figure and table mapping:** In the manuscript, **Figure 1** is the overview graphical abstract; script outputs `Fig1`–`Fig4` (and `source_data/Fig1a.csv`–`Fig4c.csv`) correspond to main manuscript **Figures 2–5**, while `ExtendedDataFig1`–`ExtendedDataFig4` (`source_data/EDFig1a.csv`–`EDFig4.csv`) remain **Extended Data Figs. 1–4**. Quantitative tables in `tables/` correspond to main **Tables 1–3** and **Extended Data Tables 1–6** (the conceptual comparison table is provided as **Supplementary Table 1** in Supplementary Information).

## Full pipeline from raw OSF data

1. Download the six public CSV files (`{baseline,evaluation,validation}_cooperation_data.csv` and `{baseline,evaluation,validation}_graph_struct_data.csv`) from https://osf.io/8ahkg (McKee et al., 2023; CC-BY 4.0) into a local folder `osf/`. Input SHA-256 checksums are recorded in `results/reconstruction_audit.json`.
2. Rebuild the panel and run all estimation/simulation stages:

```bash
python code/reconstruct.py --osf osf --out data/panel.npz
python code/run_all.py --procs 18 --stages rep,quad,fit,loco,inv,lrcal,boot,rec,sim,ko,simboot
```

Stages: `rep` (GLMM replication), `quad` (quadrature convergence), `fit` (26 full-sample fits), `loco` (leave-one-regime-out and baseline-to-new transfer), `inv` (planner-invariance fits), `lrcal` (parametric-bootstrap invariance calibration), `boot` (200 group-bootstrap replicates), `rec` (model recovery), `sim` (closed-loop simulations and sensitivity variants), `ko` (channel removal and Shapley decomposition), `simboot` (closed-loop parameter uncertainty). Pass `--quick` for a reduced smoke test. Full-scale `boot`, `lrcal`, and `rec` stages require multi-core compute (~1 h on 64 workers; several hours on 18 workers).

## Data dictionary (`data/panel.npz`)

| Array | Type & Shape | Description |
|---|---|---|
| `A` | `int8 [87, 15, 16, 16]` | Tie adjacency matrix in force during round `t` cooperation stage |
| `ACT` | `int8 [87, 15, 16]` | Executed action (`1` = cooperate, `0` = defect), after capital rule |
| `CHOICE` | `int8 [87, 15, 16]` | Recorded human choice (`1`, `0`, or `-1` for bot-occupied node-round) |
| `HUM` | `bool [87, 15, 16]` | `True` if occupied by a human participant |
| `REC` | `int8 [87, 15, 16, 16]` | Planner recommendation (`1` add, `-1` delete, `0` none) |
| `PAY` | `float64 [87, 15, 16]` | Payoff implied by edge log and executed actions |
| `PAYREC` | `float64 [87, 15, 16]` | Payoff recorded in the original logs |
| `CAP` | `float64 [87, 15, 16]` | Capital at the start of round `t` |
| `FEAS` | `bool [87, 15, 16]` | `True` if cooperation was affordable (`0.05 * k <= capital`) |
| `BOUND` | `bool [87, 15, 16]` | `True` if capital equalled cooperation cost exactly |
| `CONDI` | `int8 [87]` | Regime index (`0` Static, `1` Random rec., `2` Coop. clustering, `3` GraphNet, `4` Encouragement, `5` Neutral, `6` Max. connectivity) |
| `GROUP` | `int32 [87]` | Original group identifier |
| `BREL` | `float64 [87, 15, 16, 3]` | Released baseline neighbour columns (`Num_Neighbors`, `Num_Coop_Neighbors`, `Frac_Coop_Neighbors`); `NaN` for other regimes |
| `DEC` | `float64 [8251, 9]` | Baseline tie-acceptance records (`group_idx, round, edge, rec, decider, referent, decider_coop, referent_coop, accepted`) |

## Attribution and licence

- Code in this repository is released under the [MIT License](LICENSE).
- Underlying experimental data are from McKee, K. R., Tacchetti, A., Bakker, M. A. et al., *Scaffolding cooperation in human groups with deep reinforcement learning*, *Nature Human Behaviour* **7**, 1787–1796 (2023), https://doi.org/10.1038/s41562-023-01686-7, publicly available at https://osf.io/8ahkg under a CC-BY 4.0 licence. `code/si_planner_tables.json` is transcribed from Supplementary Tables 7–10 of that study.
