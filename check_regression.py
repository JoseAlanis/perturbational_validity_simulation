#!/usr/bin/env python3
"""Check that a rerun of the primary pipeline reproduces an archived result file.

Every array in the archive must be reproduced exactly (NaNs in the same
places) except the state-boundary diagnostics, which are exempt. Arrays that
exist only in the rerun are not compared.

The stored configuration is compared field by field rather than as text:
every archived setting must be present with the same value, and a setting
that the archive lacks must be a declared `Config` field at its default
value. A rerun with such an option left at its default therefore passes, while
a rerun that changes any archived setting, or sets such an option away from
its default, fails. Exit status is non-zero on any mismatch.

    uv run python check_regression.py NEW.npz [ARCHIVE.npz]
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from perturbsim.config import METRIC_NAMES, REGRESSION_METRIC_NAMES, Config

DEFAULT_ARCHIVE = (
    Path(__file__).resolve().parent / "results" / "archive" / "simulation_results.npz"
)
EXEMPT = {f"results__{name}" for name in METRIC_NAMES} - {
    f"results__{name}" for name in REGRESSION_METRIC_NAMES
}


def config_defaults() -> dict:
    """Default `Config` settings in their JSON form (tuples become lists)."""
    return json.loads(json.dumps(asdict(Config()), sort_keys=True))


def config_problems(archived: dict, new: dict, defaults: dict) -> tuple[list[str], list[str]]:
    """Compare stored configurations; return (problems, accepted new settings)."""
    problems, accepted = [], []
    for key, value in sorted(archived.items()):
        if key not in new:
            problems.append(f"configJson: setting {key!r} is missing from the rerun")
        elif new[key] != value:
            problems.append(f"configJson: setting {key!r} changed from {value!r} to {new[key]!r}")
    for key in sorted(set(new) - set(archived)):
        if key not in defaults:
            problems.append(f"configJson: setting {key!r} is not a declared Config field")
        elif new[key] != defaults[key]:
            problems.append(f"configJson: new setting {key!r} = {new[key]!r} "
                            f"differs from its default {defaults[key]!r}")
        else:
            accepted.append(key)
    return problems, accepted


def compare(new_path: Path, archive_path: Path) -> list[str]:
    problems = []
    with np.load(archive_path) as archive, np.load(new_path) as new:
        for key in archive.files:
            if key in EXEMPT:
                continue
            if key == "configJson":
                if key not in new.files:
                    problems.append("configJson: missing from the rerun")
                    continue
                found, accepted = config_problems(
                    json.loads(str(archive[key])), json.loads(str(new[key])),
                    config_defaults(),
                )
                problems += found
                if accepted:
                    print(f"new settings at their defaults: {', '.join(accepted)}")
                continue
            if key not in new.files:
                problems.append(f"{key}: missing from the rerun")
                continue
            old, fresh = archive[key], new[key]
            if old.shape != fresh.shape or old.dtype.kind != fresh.dtype.kind:
                problems.append(f"{key}: shape/type {old.shape} {old.dtype} "
                                f"vs {fresh.shape} {fresh.dtype}")
            elif old.dtype.kind in "fc":
                if not np.array_equal(old, fresh, equal_nan=True):
                    diff = np.nanmax(np.abs(old - fresh))
                    problems.append(f"{key}: values differ (max |diff| {diff:.3g})")
            elif not np.array_equal(old, fresh):
                problems.append(f"{key}: values differ")
        compared = len([k for k in archive.files if k not in EXEMPT])
    print(f"compared {compared} archived arrays; exempt: {', '.join(sorted(EXEMPT))}")
    return problems


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("new", type=Path)
    parser.add_argument("archive", type=Path, nargs="?", default=DEFAULT_ARCHIVE)
    args = parser.parse_args(argv)
    problems = compare(args.new, args.archive)
    if problems:
        print("REGRESSION FAILED")
        for line in problems:
            print("  " + line)
        return 1
    print("regression check passed: archived results reproduced exactly")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
