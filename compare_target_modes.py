#!/usr/bin/env python3
"""Matched comparison of the primary run under finite-difference and oracle targets.

The two primary runs share participants, calibration pools and indices, and
evaluation innovations, so each held-out system is paired with itself. For each
metric, calibration size and model the script reports the oracle and
finite-difference means, their paired difference (finite difference minus
oracle) with a percentile bootstrap interval over systems, and the valid pair
count. Conditional on the two pretrained model pairs; no training-run
uncertainty.

    uv run python compare_target_modes.py FD.npz ORACLE.npz OUT.csv
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from perturbsim.seeding import keyed_rng

METRICS = ("meanTrajectoryRMSE", "passiveRMSE", "flowRMSE", "invariantJS", "responseJS",
           "transitionProbabilityRMSECommonSaddle", "attractorError")
MODELS = ("scratch", "passive", "perturbational")


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    fd_path, oracle_path, out_path = (Path(a) for a in argv)
    rows = []
    with np.load(fd_path) as fd, np.load(oracle_path) as oracle:
        if not np.array_equal(fd["calibrationSizes"], oracle["calibrationSizes"]):
            raise SystemExit("runs do not share calibration sizes in the same order")
        if not np.array_equal(fd["testParams"], oracle["testParams"]):
            raise SystemExit("runs do not share participants")
        sizes = [int(n) for n in fd["calibrationSizes"]]
        for metric in METRICS:
            for ci, n_cal in enumerate(sizes):
                for m, model in enumerate(MODELS):
                    a = fd[f"results__{metric}"][:, ci, m]
                    b = oracle[f"results__{metric}"][:, ci, m]
                    ok = np.isfinite(a) & np.isfinite(b)
                    d = a[ok] - b[ok]
                    rng = keyed_rng("compare_target_modes", metric, n_cal, model)
                    boot = d[rng.integers(0, d.size, (10_000, d.size))].mean(axis=1)
                    lo, hi = np.percentile(boot, [2.5, 97.5])
                    rows.append({"metric": metric, "nCal": n_cal, "model": model,
                                 "n": int(ok.sum()), "meanOracle": b[ok].mean(),
                                 "meanFiniteDifference": a[ok].mean(),
                                 "diff": d.mean(), "bootLow": lo, "bootHigh": hi})
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {out_path} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
