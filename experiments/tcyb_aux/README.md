# Auxiliary experiments for the TCYB manuscript

The matched unit is a benchmark seed. The 15 interventions and their controls produce 240 Branin2 trajectories and 48 Hartmann6 trajectories. `protocol.json` lists the full design. All 288 auxiliary trajectories enter the analysis. For A1–A12 the contrast is modified controller minus full controller. For A13–A15 it is full controller minus simple reuse in the same changed environment. Negative values favor the first policy. The nominal `reuse` entry in the machine-readable summary uses reuse minus full.

## Recalculate the numerical results and figures

Run the following commands from this directory using Python with NumPy and Matplotlib. The first command extracts one JSON record per trajectory. `summarize.py` checks matched initialization, purchased costs, the final refusal, gain floors, price caps and surrogate balances wherever the protocol enforces them. It writes the full-precision endpoint table and 100,000-resample paired intervals to `endpoints.json`.

```sh
python -m zipfile -e trajectories.zip extracted_runs
python -B summarize.py extracted_runs
python -B figures.py
```

Each trajectory lists the benchmark, seed, arm, tariff, noise, budget, initialization hashes and spend, accepted pair coordinates, responses and costs, terminal regret, and cost of the refused query. Full-controller records also give the selected pool index, eligible count, reference and selected gains, reference cost, and positive standardized shortfall at each purchase. `labels` counts the 24 initial judgments. `new_points` counts all distinct produced points, including initialization. Ordered path hashes omit the refused query. Figure regeneration uses both the new endpoint table and the stored historical aggregates in `archive_metrics.json`.

## Rerun the simulations

`simulation_sources.zip` contains the study modules used by the auxiliary driver, the original cost/budget specification, and six fitted-model snapshots for the separate quadrature check. The included qEUBO source files match the upstream revision `21cd661efc25b242c9fdf5230f5828f01ff0872b`; the upstream license and source-hash manifest accompany them. [Official qEUBO implementation](https://github.com/facebookresearch/qEUBO/tree/21cd661efc25b242c9fdf5230f5828f01ff0872b)

The simulation used CPU tensors in double precision on Windows, Python 3.12.3, PyTorch 2.2.2, BoTorch 0.8.3, GPyTorch 1.9.1, linear-operator 0.3.0, Pyro 1.9.2, NumPy 1.26.4 and SciPy 1.11.4. Small changes in numerical optimization across environments can change later feedback histories. From this directory the following commands extract the study, replay one complete nominal seed, and run the separate frozen-belief audit.

```sh
python -m zipfile -e simulation_sources.zip study_sources
python -B run.py study_sources new_runs branin2 34811000 full
python -B moment_audit.py study_sources
python -B landscape.py study_sources
```

For the entire 288-run design use `python -B run.py study_sources new_runs`, followed by `python -B summarize.py new_runs`. The driver can resume an interrupted batch by skipping completed trajectory files. A separate check, `archive_metrics.py`, expects the original 128-seed fixed-feedback archive as its argument, including its confirmation input hashes. Its published aggregate time series are sufficient to reproduce the manuscript's trajectory figure. The primary confirmation and the post-screening four-method replications are distinct from this auxiliary study.
