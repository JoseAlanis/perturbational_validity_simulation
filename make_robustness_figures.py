#!/usr/bin/env python3
"""Create supplementary figures from robustness-analysis CSV files."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from perturbsim.config import Palette
from perturbsim.figures import (
    CM, FIGURE_WIDTH, apply_style, export_figure, log_axis_limits, panel_title,
)

MODEL_ORDER = (
    "scratch", "passive_frozen", "passive_full", "state_coverage",
    "input_excitation", "perturbational",
)
# Models drawn in Figure S1. The scratch MLP is recorded in the CSV but shown in
# its own supplementary figure, so it is deliberately absent from this list.
MODEL_LABELS = {
    "scratch": "Cubic from scratch",
    "scratch_mlp": "MLP from scratch",
    "passive_frozen": "Passive, embedding only",
    "passive_full": "Passive, full adaptation",
    "state_coverage": "State coverage only",
    "input_excitation": "Input excitation only",
    "perturbational": "Perturbational",
}
PALETTE = Palette()
COLORS = {
    "scratch": PALETTE.scratch,
    "scratch_mlp": "#0B3C5D",
    "passive_frozen": PALETTE.passive,
    "passive_full": "#CC79A7",
    "state_coverage": "#8C8C8C",
    "input_excitation": "#56B4E9",
    "perturbational": PALETTE.perturb,
}
MARKERS = ("o", "s", "^", "v", "P", "D")
LINESTYLES = ("--", ":", "-.", "--", ":", "-")


def read_rows(path: Path) -> list[dict]:
    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def grouped(rows: list[dict], keys: tuple[str, ...]) -> dict:
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    return groups


def select_condition(
    rows: list[dict], condition: str, models: tuple[str, ...],
    expect_runs: int | None = None,
    expect_seeds: set | None = None,
) -> tuple[list[dict], int]:
    """Rows of one condition, checked so that every plotted cell is complete.

    A run-level CSV can hold several conditions (for example the oracle core
    runs and the finite-difference runs); grouping without this filter would
    average across them. Every (calibration size, model) cell that is plotted
    must contain each run exactly once and the same set of runs as every other
    cell, namely all runs of the condition; when ``expect_runs`` is given, that
    set must have exactly that many runs, and when ``expect_seeds`` is given it
    must be exactly that set. Matching counts alone are not enough: a cell with
    one seed swapped for another would pass a count check, and with a single
    cell only an explicit seed list can expose the swap.
    """
    selected = [row for row in rows if row["condition"] == condition]
    if not selected:
        available = sorted({row["condition"] for row in rows})
        raise SystemExit(f"no rows for condition {condition!r}; available: {available}")
    expected = {row["trainingSeed"] for row in selected}
    if expect_seeds is not None:
        wanted = {str(seed) for seed in expect_seeds}
        if expected != wanted:
            raise SystemExit(
                f"condition {condition!r}: runs differ from the expected seeds "
                f"(missing {sorted(wanted - expected, key=int)}, "
                f"unexpected {sorted(expected - wanted, key=int)})"
            )
    if expect_runs is not None and len(expected) != expect_runs:
        raise SystemExit(
            f"condition {condition!r} has {len(expected)} distinct runs, "
            f"expected {expect_runs}"
        )
    cells = grouped(selected, ("calibrationSize", "model"))
    sizes = sorted({row["calibrationSize"] for row in selected}, key=int)
    for size in sizes:
        for model in models:
            runs = [row["trainingSeed"] for row in cells.get((size, model), [])]
            if len(runs) != len(set(runs)):
                raise SystemExit(
                    f"condition {condition!r}, size {size}, model {model}: "
                    f"duplicated runs {sorted(r for r in set(runs) if runs.count(r) > 1)}"
                )
            if set(runs) != expected:
                missing = sorted(expected - set(runs), key=int)
                extra = sorted(set(runs) - expected, key=int)
                raise SystemExit(
                    f"condition {condition!r}, size {size}, model {model}: "
                    f"run set differs (missing {missing}, unexpected {extra})"
                )
    return selected, len(expected)


def make_controls(rows: list[dict], output_dir: Path) -> None:
    """Figure S1 from the rows of one condition (see `select_condition`)."""
    metrics = (
        ("flowRMSEMean", "Controlled-flow RMSE"),
        ("responseJSInterpolationMean", "Response JS,\ncalibration-held-out pulse"),
        ("responseJSExtrapolationMean", "Response JS,\nout-of-support pulse"),
        ("transitionProbabilityErrorExtrapolationMean",
         "Transition-probability error,\nout-of-support pulse"),
    )
    groups = grouped(rows, ("calibrationSize", "model"))
    plotted = []
    titles = (
        "Controlled Flow", "Held-Out Response",
        "Out-of-Support Response", "Out-of-Support Outcome",
    )
    fig, axes = plt.subplots(
        2, 2, figsize=(FIGURE_WIDTH, 15.6 * CM), constrained_layout=True
    )
    fig.set_constrained_layout_pads(
        w_pad=6 / 72, h_pad=8 / 72, wspace=0.20, hspace=0.18
    )
    for ax, (metric, ylabel), title, letter in zip(
        axes.ravel(), metrics, titles, "abcd"
    ):
        for model, marker, linestyle in zip(MODEL_ORDER, MARKERS, LINESTYLES):
            sizes = sorted({int(row["calibrationSize"]) for row in rows})
            positions = np.arange(len(sizes))
            means, errors = [], []
            for size in sizes:
                values = np.array([float(row[metric]) for row in groups[(str(size), model)]])
                means.append(values.mean())
                errors.append(values.std(ddof=1))
                plotted.append({"metric": metric, "calibrationSize": size, "model": model,
                                "runs": values.size, "mean": values.mean(),
                                "sd": values.std(ddof=1)})
            ax.errorbar(
                positions, means, yerr=errors, color=COLORS[model], marker=marker,
                ls=linestyle, lw=1.8, ms=4.8, capsize=3.0,
                mfc="white" if model != "perturbational" else COLORS[model],
                alpha=0.82, label=MODEL_LABELS[model],
            )
        ax.set_xticks(positions, [str(value) for value in sizes])
        ax.set_xlim(-0.25, len(sizes) - 0.75)
        ax.set_xlabel("Calibration evaluations")
        ax.set_ylabel(ylabel)
        panel_title(ax, letter, title)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="outside lower center", ncol=3,
        fontsize=8.0, handlelength=2.3, columnspacing=1.4,
    )
    export_figure(fig, output_dir, "Figure_S1_robustness_controls")
    with (Path(output_dir) / "Figure_S1_plotted_values.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(plotted[0]))
        writer.writeheader()
        writer.writerows(plotted)


BASELINE_MODELS = ("scratch", "scratch_mlp", "passive_frozen", "perturbational")
BASELINE_STYLE = {
    "scratch": ("o", "--"), "scratch_mlp": ("s", "-."),
    "passive_frozen": ("^", ":"), "perturbational": ("D", "-"),
}
BASELINE_LABELS = {
    "scratch": "Cubic from scratch", "scratch_mlp": "MLP from scratch",
    "passive_frozen": "Passive, embedding only", "perturbational": "Perturbational",
}


def make_baselines(by_condition: dict[str, list[dict]], output_dir: Path) -> None:
    """Figure S2: baselines fitted from scratch against the pretrained models.

    One row per target mode (``by_condition`` maps a row title to the run-level
    rows of one condition, already checked by `select_condition`), three
    criteria per row. Points are means and error bars SDs of run-level means.
    """
    metrics = (
        ("flowRMSEMean", "Controlled-flow RMSE", "log"),
        ("responseJSInterpolationMean", "Response JS,\ncalibration-held-out pulse", "linear"),
        ("transitionProbabilityErrorInterpolationMean",
         "Transition-probability error,\ncalibration-held-out pulse", "linear"),
    )
    titles = ("Controlled Flow", "Held-Out Response", "Held-Out Outcome")
    n_rows = len(by_condition)
    fig = plt.figure(figsize=(FIGURE_WIDTH, 7.9 * CM * n_rows + 1.6 * CM),
                     constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=6 / 72, h_pad=8 / 72, wspace=0.10, hspace=0.06)
    subfigures = np.atleast_1d(fig.subfigures(n_rows, 1, hspace=0.04))
    plotted = []
    letters = iter("abcdefghi")
    first_axes = None
    for subfigure, (row_title, rows) in zip(subfigures, by_condition.items()):
        subfigure.suptitle(f"{row_title} targets", fontsize=9.5, fontweight="bold",
                           x=0.01, ha="left")
        row_axes = subfigure.subplots(1, 3)
        first_axes = first_axes if first_axes is not None else row_axes[0]
        groups = grouped(rows, ("calibrationSize", "model"))
        sizes = sorted({int(row["calibrationSize"]) for row in rows})
        positions = np.arange(len(sizes))
        for c, ((metric, ylabel, scale), title) in enumerate(zip(metrics, titles)):
            ax = row_axes[c]
            extents = []
            for model in BASELINE_MODELS:
                marker, linestyle = BASELINE_STYLE[model]
                means, errors = [], []
                for size in sizes:
                    values = np.array([float(row[metric]) for row in groups[(str(size), model)]])
                    means.append(values.mean())
                    errors.append(values.std(ddof=1))
                    plotted.append({"condition": row_title, "metric": metric,
                                    "calibrationSize": size, "model": model,
                                    "runs": values.size, "mean": values.mean(),
                                    "sd": values.std(ddof=1)})
                means, errors = np.array(means), np.array(errors)
                extents.append((means, errors))
                ax.errorbar(
                    positions, means, yerr=np.vstack([errors, errors]), color=COLORS[model],
                    marker=marker, ls=linestyle, lw=1.8, ms=4.8, capsize=3.0,
                    mfc="white" if model != "perturbational" else COLORS[model],
                    alpha=0.85, label=BASELINE_LABELS[model],
                )
            ax.set_yscale(scale)
            if scale == "log":
                means_all = np.concatenate([e[0] for e in extents])
                errors_all = np.concatenate([e[1] for e in extents])
                ax.set_ylim(*log_axis_limits(means_all, errors_all, errors_all))
            ax.set_xticks(positions, [str(value) for value in sizes])
            ax.set_xlim(-0.25, len(sizes) - 0.75)
            ax.set_xlabel("Calibration evaluations")
            ax.set_ylabel(ylabel)
            panel_title(ax, next(letters), title)
    handles, labels = first_axes.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4,
               fontsize=8.0, handlelength=2.3, columnspacing=1.4)
    export_figure(fig, output_dir, "Figure_S2_scratch_baselines")
    with (Path(output_dir) / "Figure_S2_plotted_values.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(plotted[0]))
        writer.writeheader()
        writer.writerows(plotted)


def make_sensitivity(rows: list[dict], output_dir: Path) -> None:
    labels = {
        "baseline": "Baseline",
        "training_population_20": "Training systems: 20",
        "training_population_100": "Training systems: 100",
        "diffusion_0.10": "Diffusion: 0.10",
        "diffusion_0.20": "Diffusion: 0.20",
        "hidden_width_12": "Hidden width: 12",
        "hidden_width_48": "Hidden width: 48",
        "embedding_dim_1": "Embedding dimension: 1",
        "embedding_dim_6": "Embedding dimension: 6",
        "calibration_perturbed_0.25": "Perturbed calibration: 25%",
        "calibration_perturbed_0.75": "Perturbed calibration: 75%",
        "pretraining_amplitude_1.20": "Pretraining amplitude: 1.20",
        "pretraining_amplitude_3.00": "Pretraining amplitude: 3.00",
        "pretraining_probability_0.015": "Pulse probability: 0.015",
        "pretraining_probability_0.070": "Pulse probability: 0.070",
    }
    order = tuple(labels)
    groups = grouped(rows, ("condition", "trainingSeed", "model"))
    metrics = (
        ("flowRMSEMean", "Controlled-flow\nRMSE ratio"),
        ("responseJSInterpolationMean", "Held-out-response\nJS ratio"),
        ("responseJSExtrapolationMean", "Out-of-support-response\nJS ratio"),
    )
    fig, axes = plt.subplots(
        1, 3, figsize=(FIGURE_WIDTH, 13.6 * CM), sharey=True,
        constrained_layout=True,
    )
    fig.set_constrained_layout_pads(w_pad=6 / 72, h_pad=8 / 72, wspace=0.16)
    y = np.arange(len(order))
    seeds = sorted({row["trainingSeed"] for row in rows})
    for ax, (metric, title), letter in zip(axes, metrics, "abc"):
        means, errors = [], []
        for condition in order:
            ratios = []
            for seed in seeds:
                for model in ("perturbational", "passive_full"):
                    if len(groups[(condition, seed, model)]) != 1:
                        raise SystemExit(f"sensitivity {condition}, seed {seed}, {model}: "
                                         f"{len(groups[(condition, seed, model)])} rows, expected 1")
                perturb = float(groups[(condition, seed, "perturbational")][0][metric])
                passive = float(groups[(condition, seed, "passive_full")][0][metric])
                ratios.append(perturb / passive)
            means.append(np.mean(ratios))
            errors.append(np.std(ratios, ddof=1))
        ax.errorbar(
            means, y, xerr=errors, fmt="o", color=PALETTE.perturb,
            ms=5.0, mfc=PALETTE.perturb, lw=1.8, capsize=3.0,
        )
        ax.axvline(1.0, color="#666666", lw=1.1, ls="--")
        ax.set_xlabel("Perturbational / passive full")
        panel_title(ax, letter, title)
        ax._panel_anchor.set_position((-0.13, 1.18))
        ax._panel_heading.set_y(1.06)
    axes[0].set_yticks(y, [labels[name] for name in order])
    axes[0].invert_yaxis()
    export_figure(fig, output_dir, "Figure_S2_sensitivity")


def write_across_run_summary(rows: list[dict], output: Path) -> None:
    groups = grouped(rows, ("condition", "calibrationSize", "model"))
    metrics = [key[:-4] for key in rows[0] if key.endswith("Mean")]
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = ["condition", "calibrationSize", "model"]
    for metric in metrics:
        fields.extend((f"{metric}AcrossRunMean", f"{metric}AcrossRunSD"))
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for key, group in sorted(groups.items()):
            row = dict(zip(fields[:3], key))
            for metric in metrics:
                values = np.array([float(item[f"{metric}Mean"]) for item in group])
                row[f"{metric}AcrossRunMean"] = values.mean()
                row[f"{metric}AcrossRunSD"] = values.std(ddof=1)
            writer.writerow(row)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core", type=Path, required=True)
    parser.add_argument("--sensitivity", type=Path, default=None,
                        help="run-level CSV of the sensitivity sweep; when omitted, "
                        "its figure and summary are skipped")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--condition", default="core",
                        help="condition plotted in Figure S1 (default: core, oracle targets)")
    parser.add_argument("--expect-runs", type=int, default=None,
                        help="required number of runs in every plotted cell")
    parser.add_argument("--expect-seeds", type=int, nargs="+", default=None,
                        help="exact seed set required in every plotted cell")
    parser.add_argument("--analysis-seeds", action="store_true",
                        help="require the ANALYSIS_SEEDS of run_robustness.py")
    parser.add_argument("--baselines", action="store_true",
                        help="also draw Figure S2 (from-scratch baselines) from the "
                        "core and finite-difference conditions of --core")
    args = parser.parse_args(argv)
    apply_style()
    core_rows = read_rows(args.core)
    sensitivity_rows = read_rows(args.sensitivity) if args.sensitivity else None
    expect_seeds = args.expect_seeds
    if args.analysis_seeds:
        from run_robustness import ANALYSIS_SEEDS
        expect_seeds = ANALYSIS_SEEDS
    selected, n_runs = select_condition(
        core_rows, args.condition, MODEL_ORDER, args.expect_runs, expect_seeds
    )
    print(f"Figure S1: condition {args.condition!r}, {n_runs} runs in every plotted cell")
    make_controls(selected, args.output_dir)
    if args.baselines:
        by_condition = {}
        for title, condition in (("Oracle", "core"), ("Finite-difference", "finite_difference_targets")):
            rows, runs = select_condition(core_rows, condition, BASELINE_MODELS,
                                          args.expect_runs, expect_seeds)
            print(f"Figure S2: condition {condition!r}, {runs} runs in every plotted cell")
            by_condition[title] = rows
        make_baselines(by_condition, args.output_dir)
    write_across_run_summary(core_rows, args.output_dir / "robustness_across_runs.csv")
    if sensitivity_rows is not None:
        make_sensitivity(sensitivity_rows, args.output_dir)
        write_across_run_summary(
            sensitivity_rows, args.output_dir / "sensitivity_across_runs.csv"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
