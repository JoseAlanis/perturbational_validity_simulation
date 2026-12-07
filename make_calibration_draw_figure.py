#!/usr/bin/env python3
"""Figure 5: calibration-draw uncertainty in the few-shot comparison.

Reads ``simulation_results.npz`` and ``calibration_repeats.npz`` from one
primary run made with ``--calibration-repeats``. For each comparator, metric
and calibration size:

1. paired difference, perturbational minus comparator, within each system and
   draw (draw 0 is the primary calibration subset);
2. average over draws within each system;
3. percentile bootstrap of the 20 system-level averages for the interval of the
   mean effect.

Within-system variability across draws is shown separately, as each system's
interquartile range across draws; no extreme percentiles are formed from
eleven draws. Everything is conditional on the primary pretrained models and
participants and carries no training-run uncertainty.

    uv run python make_calibration_draw_figure.py RUN_DIR [OUT_DIR]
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

from perturbsim.config import Palette
from perturbsim.figures import CM, FIGURE_WIDTH, apply_style, export_figure, panel_title
from perturbsim.seeding import keyed_rng

METRICS = (
    ("flowRMSE", "Controlled Flow", "Controlled-flow RMSE"),
    ("responseJS", "Response Spread", "Response-distribution JS"),
    ("transitionProbabilityRMSECommonSaddle", "Intervention Outcome", "Dose-transition RMSE"),
)
COMPARATORS = ((1, "passive", "passive pretraining"), (0, "scratch", "cubic from scratch"))
PERTURB = 2
N_BOOT = 10_000


def summarise(repeats: dict, sizes: list[int]) -> list[dict]:
    rows = []
    for c, key, label in COMPARATORS:
        for metric, _, _ in METRICS:
            values = repeats[f"repeat__{metric}"]  # (system, size, draw, model)
            for si, n_cal in enumerate(sizes):
                d = values[:, si, :, PERTURB] - values[:, si, :, c]
                per_system = np.nanmean(d, axis=1)
                ok = np.isfinite(per_system)
                per_system = per_system[ok]
                rng = keyed_rng("figure5", metric, n_cal, key)
                boot = per_system[rng.integers(0, per_system.size,
                                               (N_BOOT, per_system.size))].mean(axis=1)
                q1, q3 = np.nanpercentile(d[ok], [25, 75], axis=1)
                favour = np.nanmean(d[ok] < 0, axis=1)
                rows.append({
                    "comparator": key, "metric": metric, "nCal": n_cal,
                    "systems": int(ok.sum()), "draws": d.shape[1],
                    "meanDiff": per_system.mean(),
                    "bootLow": np.percentile(boot, 2.5), "bootHigh": np.percentile(boot, 97.5),
                    "systemsFavouringPerturbational": int(np.sum(per_system < 0)),
                    "medianWithinSystemIQR": float(np.median(q3 - q1)),
                    "medianShareOfDrawsFavouring": float(np.median(favour)),
                    "minShareOfDrawsFavouring": float(np.min(favour)),
                    "primaryDrawMeanDiff": float(np.nanmean(d[ok, 0])),
                    "_perSystem": per_system, "_q1": q1, "_q3": q3,
                })
    return rows


def draw(rows: list[dict], sizes: list[int], out_dir: Path) -> None:
    palette = Palette()
    apply_style()
    fig = plt.figure(figsize=(FIGURE_WIDTH, 15.0 * CM), constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=6 / 72, h_pad=6 / 72, wspace=0.12, hspace=0.05)
    subfigures = fig.subfigures(len(COMPARATORS), 1, hspace=0.03)
    letters = iter("abcdef")
    positions = np.arange(len(sizes))
    for subfigure, (c, key, label) in zip(subfigures, COMPARATORS):
        subfigure.suptitle(f"Perturbational pretraining minus {label}", fontsize=9.5,
                           fontweight="bold", x=0.01, ha="left")
        axes = subfigure.subplots(1, len(METRICS))
        for ax, (metric, title, ylabel) in zip(axes, METRICS):
            ax.axhline(0.0, color="#777777", lw=0.9, ls="--", zorder=1)
            for si, n_cal in enumerate(sizes):
                row = next(r for r in rows if r["comparator"] == key
                           and r["metric"] == metric and r["nCal"] == n_cal)
                jitter = np.linspace(-0.28, 0.28, row["_perSystem"].size)
                x = positions[si] + jitter
                ax.vlines(x, row["_q1"], row["_q3"], color="#9aa5b1", lw=0.9, zorder=2)
                ax.scatter(x, row["_perSystem"], s=9, color="#5b6875", zorder=3,
                           linewidths=0)
                ax.errorbar(positions[si], row["meanDiff"],
                            yerr=[[row["meanDiff"] - row["bootLow"]],
                                  [row["bootHigh"] - row["meanDiff"]]],
                            fmt="D", color=palette.perturb, ms=6.5, lw=2.2, capsize=4,
                            zorder=4)
            ax.set_xticks(positions, [str(n) for n in sizes])
            ax.set_xlim(-0.55, len(sizes) - 0.45)
            ax.set_xlabel("Calibration samples")
            ax.set_ylabel(f"Paired difference,\n{ylabel}")
            panel_title(ax, next(letters), title)
    export_figure(fig, out_dir, "Figure_5_calibration_draws")


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    run_dir = Path(argv[0])
    out_dir = Path(argv[1]) if len(argv) > 1 else run_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    with np.load(run_dir / "calibration_repeats.npz") as data:
        repeats = {k: data[k] for k in data.files}
    with np.load(run_dir / "simulation_results.npz") as main_data:
        sizes_all = [int(n) for n in main_data["calibrationSizes"]]
        sizes = [int(n) for n in repeats["repeatSizes"]]
        for name in ("flowRMSE", "responseJS", "transitionProbabilityRMSECommonSaddle"):
            primary = main_data[f"results__{name}"][:, [sizes_all.index(n) for n in sizes], :]
            if not np.array_equal(primary, repeats[f"repeat__{name}"][:, :, 0, :], equal_nan=True):
                raise SystemExit(f"draw 0 of {name} differs from the primary results")
    rows = summarise(repeats, sizes)
    draw(rows, sizes, out_dir)
    fields = [k for k in rows[0] if not k.startswith("_")]
    with (out_dir / "Figure_5_values.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: r[k] for k in fields} for r in rows)
    share = repeats["repeatPerturbedShare"]
    print("perturbed share of calibration subsets, by size:",
          {n: sorted(set(np.round(share[:, i, :].ravel(), 3))) for i, n in enumerate(sizes)})
    print(f"Figure 5 and values written to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
