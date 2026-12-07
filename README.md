# Perturbational validity simulation

Contains supplemental materials and code to reproduce the results of the manuscript
*Perturbational Validity as an Evaluation Criterion for Foundation Models of Brain
Dynamics: A Proof-of-Principle Simulation*

<p align="center">
  <img src="assets/perturbation_example.png" width="420"
       alt="A controlled input drives a bistable latent state across the basin boundary; the observed signal switches from state 1 to state 2.">
</p>

<p align="center">
  <em>A controlled input drives the latent state across the basin boundary.
  Passive observation alone never reveals this transition.</em>
</p>

The code runs a controlled proof of principle experiment: after limited adaptation to
a new system, does a population-pretrained model still predict what happens when
the system is actively driven?

Stochastic bistable systems are generated from a shared population family. Two
otherwise identical small multilayer perceptrons are pretrained on drift
evaluations sampled from either passive or input-driven trajectories. For each
held-out system the shared weights are frozen and only a three-dimensional
embedding is adapted. Two models fitted from scratch serve as comparators that
are not pretrained: a correctly specified cubic model and the same network
architecture fitted to the calibration set alone. Models are compared on
time-series accuracy, dynamical structure, and responses to perturbations
excluded from calibration.

The main code is Python. The MATLAB script in `matlab/` is the early "sandbox"
of the original idea, written by Hamidreza Jamalabadi, that we used to pilot the
simulation. The Python implementation is based on it and extends it. The MATLAB
script is kept as the historical prototype and does not reproduce the analyses
of the manuscript.

## Requirements

Python 3.13 with [uv](https://docs.astral.sh/uv/). Figure 1 additionally needs
`pdflatex`.

## Reproduce

```bash
make test        # numerical checks of the simulation package
make reproduce   # everything below, in order
```

Or step by step:

| Target | What it runs |
| --- | --- |
| `make primary` | primary run (seed 11) with ten further calibration draws, and the Figure 3 system redrawn with three evaluations |
| `make finite-difference` | primary run with finite-difference targets |
| `make runs` | twenty independent end-to-end runs, with oracle and finite-difference targets |
| `make sampling` | stratified against uniform calibration sampling, twenty runs |
| `make pool` | driven against idealised passive calibration, twenty runs |
| `make figures` | figures drawn from the saved results of the targets above |
| `make tables` | paired contrasts, state-boundary reports and the LaTeX tables |
| `make figure1` | the schematic Figure 1 |

The simulations are the expensive part. The repeated-run analyses work in
blocks, one per condition and seed, with 20 to 40 blocks per analysis and
several minutes per block on one core. `make WORKERS=16 runs` sets the number of
parallel processes (default 12). Results do not depend on that number. A
repeated-run analysis that is interrupted continues from its finished blocks
when it is started again.

Everything is written under `results/`, which is not tracked:

| Item | File |
| --- | --- |
| Fig. 1 | `results/figure1/Figure_1_concept.pdf` |
| Fig. 2 | `results/primary/Figure_2_coverage.pdf` |
| Fig. 3 | `results/primary/Figure_3_mechanistic_validation.pdf` |
| Fig. 4 | `results/primary/Figure_4_few_shot_metrics.pdf` |
| Fig. 5 | `results/primary/figures/Figure_5_calibration_draws.pdf` |
| Fig. S1 | `results/runs20/figures/Figure_S1_robustness_controls.pdf` |
| Fig. S2 | `results/runs20/figures/Figure_S2_scratch_baselines.pdf` |
| Fig. S3 | `results/primary_fd/figures/Figure_S3_finite_difference_targets.pdf` |
| Fig. S4 | `results/runs20_sampling/analysis/Figure_S4_uniform_sampling.pdf` |
| Fig. S5 | `results/primary_example_n3/Figure_3_mechanistic_validation.pdf` |
| Fig. S6 | `results/runs20_pool/analysis/Figure_pool_calibration.pdf` |
| Tables S3 and S5 to S9 | `results/runs20/tables/` |

Each figure is also written as PNG, TIFF, and EPS. Subject-level and run-level
metrics are written as CSV alongside them.

## Saved summaries

`reported/` holds the summary files behind the numbers in the manuscript, as
CSV and LaTeX, so that they can be checked without rerunning the simulations.
Its folders mirror `results/`. They include the run-level metrics of the
repeated runs, the paired contrasts with their intervals (also for the
out-of-support pulse), the state-boundary counts, the values behind Figures 4,
5, S1 and S2, and the generated table bodies. Result arrays and figures are not
stored. After a rerun, each file under `results/` can be compared with its
counterpart under `reported/`.

## Layout

```
perturbsim/                       simulation, models, metrics, figures
run_simulation.py                 primary run: Figures 2-4, calibration repeats
run_robustness.py                 repeated end-to-end runs and matched controls
make_calibration_draw_figure.py   Figure 5
make_robustness_figures.py        Figures S1 and S2
make_target_mode_figure.py        Figure S3
compare_sampling.py               Figure S4 and the sampling effect
compare_calibration_pools.py      Figure S6 and the calibration-pool effect
compare_target_modes.py           each system paired across target modes
paired_contrasts.py               paired model contrasts with intervals
boundary_report.py                state-boundary counts and restricted comparison
make_supplement_tables.py         LaTeX tables from the saved results
pilot_scratch_mlp.py              pilot that fixed the training budget of the
                                  network fitted from scratch
check_regression.py               compares two result files array by array
test_perturbsim.py                numerical checks
reported/                         saved summaries behind the reported numbers
figure1/                          schematic panels and vector compositor
matlab/                           original MATLAB prototype
```

`run_simulation.py --stage figures` replots from the cached results without
rerunning the simulation. `--quick` runs a reduced configuration for checking
the pipeline. Its numbers are not the reported ones.

Results are deterministic given a seed. The primary seed is 11. The repeated
runs use twenty seeds, namely 11, 23, 37, 51, 71 and 101 to 115, which are the
default of `run_robustness.py`. Seed 1001 was used only for the pilot of the
network fitted from scratch and is refused for analysis.

## Reference

Simulation code for a manuscript on perturbational validity for foundation
models of brain dynamics. Citation details will be added on publication.

## License

BSD 3-Clause. See `LICENSE`.
