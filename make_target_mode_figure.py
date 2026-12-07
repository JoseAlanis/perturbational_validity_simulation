#!/usr/bin/env python3
"""Figure S3: the primary analysis under finite-difference targets.

Draws the six Figure 4 criteria from a finite-difference primary run in the
Figure 4 layout, after checking that it is matched to the oracle primary run:
same configuration apart from the target mode, same participants and
calibration sizes, and the same population states. The oracle run itself is
not drawn; it is Figure 4.

    uv run python make_target_mode_figure.py FD_DIR ORACLE_DIR OUT_DIR
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from perturbsim import Config, Palette
from perturbsim.figures import apply_style, make_target_mode_figure
from perturbsim.storage import RESULTS_FILENAME, load_results


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    fd_dir, oracle_dir, out_dir = (Path(a) for a in argv)
    fd_cfg, oracle_cfg = Config(target_mode="finiteDifference"), Config()
    fd = load_results(fd_dir / RESULTS_FILENAME, expected_cfg=fd_cfg)
    oracle = load_results(oracle_dir / RESULTS_FILENAME, expected_cfg=oracle_cfg)
    checks = {
        "participants": np.array_equal(
            [tuple(vars(p).values()) for p in fd["testParams"]],
            [tuple(vars(p).values()) for p in oracle["testParams"]]),
        "calibration sizes": np.array_equal(fd["calibrationSizes"], oracle["calibrationSizes"]),
        "population states": np.array_equal(fd["populationPerturbX"], oracle["populationPerturbX"]),
        "calibration-pool composition": np.array_equal(fd["coverageStats"], oracle["coverageStats"]),
    }
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise SystemExit(f"runs are not matched: {', '.join(failed)} differ")
    print("matched runs: " + ", ".join(checks))
    apply_style()
    make_target_mode_figure(fd_cfg, fd["results"], Palette(), out_dir)
    print(f"Figure S3 written to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
