#!/usr/bin/env python3
"""Stratified versus uniform calibration sampling across twenty runs.

Both conditions share every keyed stream, so each (run, system, size, model)
is paired across the two schemes and differs only in how the calibration
subset is drawn from the same pool. Outputs:

* ``perturbed_share.csv``: realised share of calibration samples with
  |u| > 0.15, per scheme and size, including how often a uniform draw has none.
* ``sampling_effect.csv``: uniform minus stratified error, averaged over
  systems within each run; across runs mean, 95% t interval and the number of
  runs in which uniform sampling gave the higher error (descriptive).
* ``Figure_S4_uniform_sampling``: errors under uniform sampling, and the
  paired effect of uniform against stratified sampling.

Before anything is written, the stratified condition is checked against the
existing core runs at the sizes they share: the models must match exactly.

    uv run python compare_sampling.py SAMPLING_DIR CORE_RUNS_DIR
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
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
    ("flowRMSE", "Controlled Flow", "Controlled-flow RMSE", "log"),
    ("responseJSInterpolation", "Held-Out Response", "Response JS,\ncalibration-held-out pulse", "linear"),
    ("transitionProbabilityErrorInterpolation", "Held-Out Outcome",
     "Transition-probability error,\ncalibration-held-out pulse", "linear"),
)


def read(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    sampling_dir, core_dir = Path(argv[0]), Path(argv[1])
    out = sampling_dir / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    rows = read(sampling_dir / "robustness_subject_level.csv")
    key = lambda r: (r["trainingSeed"], r["subject"], r["calibrationSize"], r["model"])
    by = {c: {key(r): r for r in rows if r["condition"] == c}
          for c in ("stratified_sampling", "uniform_sampling")}

    # Consistency: stratified sampling must reproduce the core runs where they overlap.
    core = {key(r): r for r in read(core_dir / "robustness_subject_level.csv")
            if r["condition"] == "core"}
    shared = [k for k in by["stratified_sampling"] if k in core]
    mismatch = [k for k in shared
                if any(by["stratified_sampling"][k][m] != core[k][m] for m in METRICS)]
    if not shared or mismatch:
        raise SystemExit(f"stratified condition does not reproduce the core runs "
                         f"({len(mismatch)} of {len(shared)} shared rows differ)")
    print(f"stratified condition reproduces {len(shared)} core rows exactly")

    seeds = sorted({r["trainingSeed"] for r in rows}, key=int)
    sizes = sorted({int(r["calibrationSize"]) for r in rows})

    share_rows = []
    for condition in by:
        for n in sizes:
            share = np.array([float(r["calibrationPerturbedFraction"])
                              for k, r in by[condition].items()
                              if k[2] == str(n) and k[3] == "perturbational"])
            share_rows.append({"condition": condition, "nCal": n, "draws": share.size,
                               "meanShare": share.mean(), "shareZero": np.mean(share == 0),
                               "shareAll": np.mean(share == 1)})
    with (out / "perturbed_share.csv").open("w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(share_rows[0])); w.writeheader(); w.writerows(share_rows)

    effect_rows, run_means = [], defaultdict(dict)
    for model in MODELS:
        for metric in METRICS:
            for n in sizes:
                per_run, uni, strat = [], [], []
                for seed in seeds:
                    ks = [k for k in by["uniform_sampling"]
                          if k[0] == seed and k[2] == str(n) and k[3] == model]
                    u = np.array([float(by["uniform_sampling"][k][metric]) for k in ks])
                    s = np.array([float(by["stratified_sampling"][k][metric]) for k in ks])
                    assert len(ks) == 20
                    per_run.append(np.mean(u - s)); uni.append(u.mean()); strat.append(s.mean())
                d = np.array(per_run)
                half = stats.t.ppf(0.975, d.size - 1) * d.std(ddof=1) / np.sqrt(d.size)
                run_means[(model, metric, n)] = (np.array(uni), np.array(strat), d)
                effect_rows.append({"model": model, "metric": metric, "nCal": n, "runs": d.size,
                                    "meanUniform": np.mean(uni), "meanStratified": np.mean(strat),
                                    "meanDiff": d.mean(), "tLow": d.mean() - half,
                                    "tHigh": d.mean() + half,
                                    "runsUniformWorse": int(np.sum(d > 0))})
    with (out / "sampling_effect.csv").open("w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(effect_rows[0])); w.writeheader(); w.writerows(effect_rows)

    apply_style()
    fig, axes = plt.subplots(2, 3, figsize=(FIGURE_WIDTH, 15.6 * CM), constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=6 / 72, h_pad=8 / 72, wspace=0.12, hspace=0.12)
    positions = np.arange(len(sizes))
    letters = iter("abcdef")
    for col, (metric, title, ylabel, scale) in enumerate(PLOT_METRICS):
        top, bottom = axes[0, col], axes[1, col]
        extents = []
        for model in PLOT_MODELS:
            marker, ls = BASELINE_STYLE[model]
            uni, strat, d = zip(*(run_means[(model, metric, n)] for n in sizes))
            means = np.array([u.mean() for u in uni]); sd = np.array([u.std(ddof=1) for u in uni])
            extents.append((means, sd))
            top.errorbar(positions, means, yerr=np.vstack([sd, sd]), color=COLORS[model],
                         marker=marker, ls=ls, lw=1.8, ms=4.6, capsize=3,
                         mfc="white" if model != "perturbational" else COLORS[model],
                         alpha=0.85, label=BASELINE_LABELS[model])
            offset = (PLOT_MODELS.index(model) - 1.5) * 0.09
            dm = np.array([x.mean() for x in d])
            half = np.array([stats.t.ppf(0.975, x.size - 1) * x.std(ddof=1) / np.sqrt(x.size)
                             for x in d])
            bottom.errorbar(positions + offset, dm, yerr=half, color=COLORS[model],
                            marker=marker, ls="none", ms=4.6, capsize=3,
                            mfc="white" if model != "perturbational" else COLORS[model])
        top.set_yscale(scale)
        if scale == "log":
            means_all = np.concatenate([e[0] for e in extents])
            sd_all = np.concatenate([e[1] for e in extents])
            top.set_ylim(*log_axis_limits(means_all, sd_all, sd_all))
        bottom.axhline(0.0, color="#777777", lw=0.9, ls="--")
        for ax in (top, bottom):
            ax.set_xticks(positions, [str(n) for n in sizes])
            ax.set_xlabel("Calibration evaluations")
        top.set_ylabel(ylabel)
        bottom.set_ylabel("Uniform minus stratified")
        panel_title(top, next(letters), title)
    for col, (_, title, _, _) in enumerate(PLOT_METRICS):
        panel_title(axes[1, col], "def"[col], f"Sampling Effect")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, fontsize=8.0,
               handlelength=2.3, columnspacing=1.4)
    export_figure(fig, out, "Figure_S4_uniform_sampling")
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
