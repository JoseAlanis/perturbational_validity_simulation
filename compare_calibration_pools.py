#!/usr/bin/env python3
"""Idealised passive versus driven calibration across twenty runs.

Prespecified question: how much intervention-prediction accuracy survives when
participant calibration supplies no direct information about input gain?

Both conditions share every keyed stream, including the process innovations of
the calibration episodes; the passive pool has exactly zero input. Each (run,
system, size, model) is therefore paired across the two pools. Outputs, in
``POOL_DIR/analysis``:

* ``pool_coverage.csv``: state coverage of the two pools (left basin, within
  0.15 of the true saddle, right basin) and the perturbed share of the
  calibration sets.
* ``pool_effect.csv``: passive minus driven error, averaged over systems within
  each run; across runs mean, 95% t interval and the number of runs in which
  passive calibration gave the higher error (descriptive). The primary
  contrast is perturbational pretraining on controlled-flow RMSE, response
  JS and transition-probability error at the calibration-held-out pulse;
  landscape RMSE, which does not involve the input gain, is the check.
* ``pool_boundary.csv``: fits reaching the state boundary per pulse (union of
  the two ensembles), both pools.
* ``Figure_pool_calibration``: errors under passive calibration, and the
  paired effect of passive against driven calibration.

The driven condition is first checked against the existing core runs: shared
rows must match exactly.

    uv run python compare_calibration_pools.py POOL_DIR CORE_RUNS_DIR
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from make_robustness_figures import BASELINE_LABELS, BASELINE_STYLE, COLORS
from perturbsim.figures import (
    CM, FIGURE_WIDTH, apply_style, export_figure, log_axis_limits, panel_title,
)

METRICS = ("flowRMSE", "landscapeRMSE", "responseJSInterpolation", "responseJSExtrapolation",
           "transitionProbabilityErrorInterpolation", "transitionProbabilityErrorExtrapolation")
MODELS = ("scratch", "scratch_mlp", "passive_frozen", "passive_full", "perturbational")
PLOT_MODELS = ("scratch", "scratch_mlp", "passive_frozen", "perturbational")
PLOT_METRICS = (
    # Without the driven reference curves the values span less than a decade,
    # so a linear axis reads more easily than a logarithmic one.
    ("flowRMSE", "Flow", "Controlled-flow RMSE", "linear"),
    ("responseJSInterpolation", "Response", "Response JS,\ncalibration-held-out pulse", "linear"),
    ("transitionProbabilityErrorInterpolation", "Outcome",
     "Transition-probability error,\ncalibration-held-out pulse", "linear"),
    ("landscapeRMSE", "Landscape", "Unforced landscape RMSE", "linear"),
)
CONDITIONS = ("driven_calibration", "passive_calibration")


def read(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    pool_dir, core_dir = Path(argv[0]), Path(argv[1])
    out = pool_dir / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    rows = read(pool_dir / "robustness_subject_level.csv")
    key = lambda r: (r["trainingSeed"], r["subject"], r["calibrationSize"], r["model"])
    by = {c: {key(r): r for r in rows if r["condition"] == c} for c in CONDITIONS}

    core = {key(r): r for r in read(core_dir / "robustness_subject_level.csv")
            if r["condition"] == "core"}
    shared = [k for k in by["driven_calibration"] if k in core]
    mismatch = [k for k in shared
                if any(by["driven_calibration"][k][m] != core[k][m] for m in METRICS)]
    if not shared or mismatch:
        raise SystemExit(f"driven condition does not reproduce the core runs "
                         f"({len(mismatch)} of {len(shared)} shared rows differ)")
    print(f"driven condition reproduces {len(shared)} core rows exactly")

    seeds = sorted({r["trainingSeed"] for r in rows}, key=int)
    sizes = sorted({int(r["calibrationSize"]) for r in rows})

    coverage = []
    for condition in CONDITIONS:
        sel = [r for k, r in by[condition].items() if k[3] == "perturbational" and k[2] == str(sizes[0])]
        row = {"condition": condition, "pools": len(sel)}
        for column in ("poolLeftFraction", "poolNearSaddleFraction", "poolRightFraction"):
            values = np.array([float(r[column]) for r in sel])
            row[f"{column}Mean"] = values.mean()
            row[f"{column}Min"] = values.min()
        for n in sizes:
            share = [float(r["calibrationPerturbedFraction"]) for k, r in by[condition].items()
                     if k[3] == "perturbational" and k[2] == str(n)]
            row[f"perturbedShareN{n}"] = float(np.mean(share))
        coverage.append(row)
    write(out / "pool_coverage.csv", coverage)

    effect_rows, run_means = [], {}
    for model in MODELS:
        for metric in METRICS:
            for n in sizes:
                per_run, passive, driven = [], [], []
                for seed in seeds:
                    ks = [k for k in by["passive_calibration"]
                          if k[0] == seed and k[2] == str(n) and k[3] == model]
                    assert len(ks) == 20, (model, metric, n, seed, len(ks))
                    a = np.array([float(by["passive_calibration"][k][metric]) for k in ks])
                    b = np.array([float(by["driven_calibration"][k][metric]) for k in ks])
                    per_run.append(np.mean(a - b)); passive.append(a.mean()); driven.append(b.mean())
                d = np.array(per_run)
                half = stats.t.ppf(0.975, d.size - 1) * d.std(ddof=1) / np.sqrt(d.size)
                run_means[(model, metric, n)] = (np.array(passive), np.array(driven), d)
                effect_rows.append({
                    "model": model, "metric": metric, "nCal": n, "runs": d.size,
                    "role": ("primary" if model == "perturbational" and metric in (
                        "flowRMSE", "responseJSInterpolation",
                        "transitionProbabilityErrorInterpolation") else
                        "check" if model == "perturbational" and metric == "landscapeRMSE"
                        else "secondary"),
                    "meanDriven": np.mean(driven), "meanPassive": np.mean(passive),
                    "meanDiff": d.mean(), "tLow": d.mean() - half, "tHigh": d.mean() + half,
                    "runsPassiveWorse": int(np.sum(d > 0)),
                })
    write(out / "pool_effect.csv", effect_rows)

    def hit(row, pulse):
        return any(float(row[f"maxAbsState{kind}{pulse}"]) >= 2.3 for kind in ("Response", "Transition"))
    boundary = []
    for condition in CONDITIONS:
        for model in MODELS:
            for n in sizes:
                sel = [r for k, r in by[condition].items() if k[3] == model and k[2] == str(n)]
                boundary.append({"condition": condition, "model": model, "nCal": n,
                                 "fits": len(sel),
                                 "clipHeldOut": sum(hit(r, "Interpolation") for r in sel),
                                 "clipOutOfSupport": sum(hit(r, "Extrapolation") for r in sel)})
    write(out / "pool_boundary.csv", boundary)

    apply_style()
    fig, axes = plt.subplots(2, 4, figsize=(FIGURE_WIDTH, 13.8 * CM), constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=10 / 72, h_pad=6 / 72, wspace=0.08, hspace=0.10)
    positions = np.arange(len(sizes))
    letters = iter("abcdefgh")
    for col, (metric, title, ylabel, scale) in enumerate(PLOT_METRICS):
        top, bottom = axes[0, col], axes[1, col]
        extents = []
        for model in PLOT_MODELS:
            marker, ls = BASELINE_STYLE[model]
            passive, driven, d = zip(*(run_means[(model, metric, n)] for n in sizes))
            means = np.array([x.mean() for x in passive]); sd = np.array([x.std(ddof=1) for x in passive])
            extents.append((means, sd))
            top.errorbar(positions, means, yerr=np.vstack([sd, sd]), color=COLORS[model],
                         marker=marker, ls=ls, lw=1.6, ms=4.2, capsize=2.5,
                         mfc="white" if model != "perturbational" else COLORS[model],
                         alpha=0.85, label=BASELINE_LABELS[model])
            offset = (PLOT_MODELS.index(model) - 1.5) * 0.09
            dm = np.array([x.mean() for x in d])
            half = np.array([stats.t.ppf(0.975, x.size - 1) * x.std(ddof=1) / np.sqrt(x.size)
                             for x in d])
            bottom.errorbar(positions + offset, dm, yerr=half, color=COLORS[model],
                            marker=marker, ls="none", ms=4.2, capsize=2.5,
                            mfc="white" if model != "perturbational" else COLORS[model])
        top.set_yscale(scale)
        if scale == "log":
            top.set_ylim(*log_axis_limits(np.concatenate([e[0] for e in extents]),
                                          np.concatenate([e[1] for e in extents]),
                                          np.concatenate([e[1] for e in extents])))
        bottom.axhline(0.0, color="#777777", lw=0.9, ls="--")
        for ax in (top, bottom):
            ax.set_xticks(positions, [str(n) for n in sizes])
        top.set_ylabel(ylabel)
        bottom.set_ylabel("Passive minus driven")
        panel_title(top, next(letters), title)
    for col in range(len(PLOT_METRICS)):
        panel_title(axes[1, col], "efgh"[col], "Effect")
    fig.supxlabel("Calibration evaluations", fontsize=9.0)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=4, fontsize=8.0,
               handlelength=2.3, columnspacing=1.4)
    export_figure(fig, out, "Figure_pool_calibration")
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
