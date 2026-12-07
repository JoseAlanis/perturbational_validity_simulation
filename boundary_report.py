#!/usr/bin/env python3
"""State-boundary report for the primary run.

Reads a primary ``simulation_results.npz`` produced with the extended
boundary diagnostics and writes:

* counts of held-out systems whose fitted model reached the state clip, per
  model and calibration size, overall and per simulated object;
* mean fraction of simulated states on the boundary, per object;
* a restricted comparison: one exclusion mask per calibration size (systems
  whose from-scratch fit reached the clip anywhere), applied to all three
  models, next to the full-sample means. This is a subset analysis that asks
  whether the ranking persists among the remaining systems. It does not show
  that the boundary convention is harmless;
* the largest state reached by the true system in every evaluation object,
  re-simulated from the archived participants with the evaluation's own seeds.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from perturbsim import Config
from perturbsim.dynamics import (
    initial_state_from_params,
    simulate_ensemble,
    simulate_subject,
    true_drift_fn,
)
from perturbsim.evaluate import MEAN_TRAJECTORY_CHECK_REPLICATES
from perturbsim.seeding import keyed_seed
from perturbsim.storage import params_from_array

ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = ROOT / "results" / "primary" / "simulation_results.npz"
MODELS = ("scratch", "passive", "perturbational")
OBJECTS = {
    "boundaryFractionRollouts": "deterministic rollouts",
    "boundaryFractionOccupancy": "occupancy ensemble",
    "boundaryFractionResponse": "response ensemble",
    "boundaryFractionDose": "dose-grid ensembles",
    "boundaryFractionMeanTrajectory": "mean-trajectory ensemble",
}
PRIMARY_METRICS = (
    "meanTrajectoryRMSE", "flowRMSE", "invariantJS", "responseJS",
    "transitionProbabilityRMSECommonSaddle", "attractorError",
)


def truth_maxima(cfg: Config, test_params) -> dict[str, float]:
    """Largest |x| of the true system in each evaluation object."""
    out = {k: 0.0 for k in (
        "passive", "pulse", "occupancy", "response", "dose",
        "meanTrajectory", "meanTrajectory200",
    )}
    u_passive = np.zeros(cfg.test_steps)
    u_test = cfg.pulse_input(cfg.test_pulse_amplitude)
    for s, p in enumerate(test_params, start=1):
        truth = true_drift_fn(p)
        x0 = initial_state_from_params(p)
        x = simulate_subject(p, u_passive, cfg, x0, np.random.default_rng(10000 + s))
        out["passive"] = max(out["passive"], float(np.max(np.abs(x))))
        x = simulate_subject(p, u_test, cfg, x0, np.random.default_rng(20000 + s))
        out["pulse"] = max(out["pulse"], float(np.max(np.abs(x))))
        e = simulate_ensemble(truth, np.zeros(cfg.invariant_steps), cfg, x0,
                              cfg.distribution_replicates, p.sigma, 31000 + s)
        out["occupancy"] = max(out["occupancy"], float(np.max(np.abs(e))))
        e = simulate_ensemble(truth, u_test, cfg, x0,
                              cfg.distribution_replicates, p.sigma, 32000 + s)
        out["response"] = max(out["response"], float(np.max(np.abs(e))))
        for name, replicates, purpose in (
            ("meanTrajectory", cfg.distribution_replicates, "mean_trajectory_ensemble"),
            ("meanTrajectory200", MEAN_TRAJECTORY_CHECK_REPLICATES,
             "mean_trajectory_ensemble_check"),
        ):
            e = simulate_ensemble(truth, u_passive, cfg, x0, replicates, p.sigma,
                                  keyed_seed(cfg.seed, purpose, s))
            out[name] = max(out[name], float(np.max(np.abs(e))))
        for k, amplitude in enumerate(cfg.test_amplitude_grid):
            e = simulate_ensemble(truth, cfg.pulse_input(amplitude), cfg, x0,
                                  cfg.distribution_replicates, p.sigma, 61000 + s + k + 1)
            out["dose"] = max(out["dose"], float(np.max(np.abs(e))))
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("npz", type=Path, nargs="?", default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    out_dir = args.output_dir or args.npz.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    with np.load(args.npz) as data:
        cfg = Config(**json.loads(str(data["configJson"])))
        if "results__boundaryFractionDose" not in data.files:
            raise SystemExit("input lacks the extended boundary diagnostics; rerun primary")
        sizes = [int(n) for n in data["calibrationSizes"]]
        reached = data["results__maxAbsState"] >= cfg.state_clip  # (sys, size, model)
        fractions = {k: data[f"results__{k}"] for k in OBJECTS}
        metrics = {k: data[f"results__{k}"] for k in PRIMARY_METRICS}
        test_params = params_from_array(data["testParams"])
        population_max = float(max(np.max(np.abs(data["populationPassiveX"])),
                                   np.max(np.abs(data["populationPerturbX"]))))
        model_max = data["results__maxAbsState"].max(axis=(0, 1))

    n_sys = reached.shape[0]
    lines = ["# State-boundary report (primary run)", ""]

    # Counts per model and size, overall and per object.
    count_rows = []
    for ci, n_cal in enumerate(sizes):
        row = {"nCal": n_cal}
        for m, model in enumerate(MODELS):
            row[f"{model}_any"] = int(reached[:, ci, m].sum())
            for key in OBJECTS:
                row[f"{model}_{key}"] = int(np.sum(fractions[key][:, ci, m] > 0))
        count_rows.append(row)
    with (out_dir / "boundary_counts.csv").open("w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(count_rows[0]))
        w.writeheader()
        w.writerows(count_rows)

    lines += [f"Systems (of {n_sys}) whose fitted model reached |x| = {cfg.state_clip} "
              "in any simulated object:", "",
              "| n_cal | scratch | passive | perturbational |", "|---:|---:|---:|---:|"]
    lines += [f"| {r['nCal']} | {r['scratch_any']} | {r['passive_any']} | "
              f"{r['perturbational_any']} |" for r in count_rows]
    lines += ["", "Largest |x| per model over all systems, sizes and objects: "
              + ", ".join(f"{m} {v:.3f}" for m, v in zip(MODELS, model_max)), ""]

    lines += ["Per object, systems with any state on the boundary, and the mean "
              "fraction of states on the boundary among those systems (scratch model):", "",
              "| n_cal | " + " | ".join(OBJECTS.values()) + " |",
              "|---:|" + "---|" * len(OBJECTS)]
    for ci, n_cal in enumerate(sizes):
        cells = []
        for key in OBJECTS:
            f = fractions[key][:, ci, 0]
            hit = f > 0
            cells.append(f"{int(hit.sum())} ({np.mean(f[hit]):.2f})" if hit.any() else "0")
        if any(c != "0" for c in cells):
            lines.append(f"| {n_cal} | " + " | ".join(cells) + " |")
    for m, model in ((1, "passive"), (2, "perturbational")):
        hits = {OBJECTS[k]: int(np.sum(fractions[k][:, :, m] > 0)) for k in OBJECTS}
        lines.append(f"\n{model}: system-size cells with any boundary state per object: {hits}")
    lines.append("")

    # Restricted comparison with one common mask per size.
    lines += ["Restricted comparison: systems whose scratch fit reached the boundary "
              "are excluded for all three models (full-sample means in brackets).", "",
              "| metric | n_cal | kept | scratch | passive | perturbational | perturbational lowest |",
              "|---|---:|---:|---:|---:|---:|---|"]
    subset_rows = []
    for metric in PRIMARY_METRICS:
        for n_cal in (2, 3, 5):
            ci = sizes.index(n_cal)
            keep = ~reached[:, ci, 0]
            vals = metrics[metric][:, ci, :]
            restricted = [np.nanmean(vals[keep, m]) for m in range(3)]
            full = [np.nanmean(vals[:, m]) for m in range(3)]
            lowest = restricted[2] < min(restricted[0], restricted[1])
            subset_rows.append({"metric": metric, "nCal": n_cal, "kept": int(keep.sum()),
                                **{f"{mo}_restricted": r for mo, r in zip(MODELS, restricted)},
                                **{f"{mo}_full": f for mo, f in zip(MODELS, full)},
                                "perturbationalLowestRestricted": lowest})
            lines.append(
                f"| {metric} | {n_cal} | {int(keep.sum())} | "
                + " | ".join(f"{r:.3f} [{f:.3f}]" for r, f in zip(restricted, full))
                + f" | {'yes' if lowest else 'no'} |")
    with (out_dir / "boundary_subset.csv").open("w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(subset_rows[0]))
        w.writeheader()
        w.writerows(subset_rows)

    # Truth.
    tmax = truth_maxima(cfg, test_params)
    lines += ["", f"True system, largest |x|: population data {population_max:.3f}; "
              + ", ".join(f"{k} {v:.3f}" for k, v in tmax.items()), ""]
    (out_dir / "boundary_report.md").write_text("\n".join(lines))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
