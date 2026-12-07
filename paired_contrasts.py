#!/usr/bin/env python3
"""Paired model contrasts with uncertainty, for the primary run and repeated runs.

Two blocks, never pooled, because they use different units and metric sets:

Primary run (``--primary``, a ``simulation_results.npz``). Unit: held-out
system. For each metric and calibration size, the paired difference
focal - comparator is formed within each system; reported are its mean, a
percentile bootstrap interval over systems, and the ratio of model means
(comparator / focal) with its own bootstrap interval. Everything is
conditional on the primary pretrained models and carries no training-run
uncertainty.

Repeated runs (``--robustness``, a subject-level robustness CSV). Unit:
independent end-to-end run. Within each run, paired differences are averaged
over systems to one run-level difference; across runs, reported are the mean,
SD, a t interval, a percentile bootstrap interval over runs, and how many runs
favour the focal model (descriptive). The ratio is a ratio of across-run means
of run-level model means, bootstrapped over runs as paired aggregates; it is
not the exponentiated mean log-ratio, which estimates a geometric-mean ratio.

All metrics are errors, so a negative difference and a ratio above one favour
the focal model. Pairs with a non-finite value are dropped and the number of
valid pairs is reported with every estimate.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from scipy import stats

from perturbsim.seeding import keyed_rng

ROOT = Path(__file__).resolve().parent
DEFAULT_PRIMARY = ROOT / "results" / "primary" / "simulation_results.npz"
DEFAULT_OUTPUT = ROOT / "results" / "paired_contrasts"

PRIMARY_METRICS = (
    "meanTrajectoryRMSE",
    "passiveRMSE",
    "flowRMSE",
    "invariantJS",
    "responseJS",
    "transitionProbabilityRMSECommonSaddle",
    "attractorError",
)
PRIMARY_MODELS = dict(zip(("scratch", "passive", "perturbational"), range(3)))
PRIMARY_CONTRASTS = (("perturbational", "passive"), ("perturbational", "scratch"))

ROBUSTNESS_METRICS = (
    "flowRMSE",
    "landscapeRMSE",
    "responseJSInterpolation",
    "transitionProbabilityErrorInterpolation",
    "responseJSExtrapolation",
    "transitionProbabilityErrorExtrapolation",
)
ROBUSTNESS_CONTRASTS = (
    ("perturbational", "passive_frozen"),
    ("perturbational", "passive_full"),
    ("perturbational", "scratch"),
    ("perturbational", "scratch_mlp"),
    ("input_excitation", "state_coverage"),
    ("perturbational", "input_excitation"),
)

FIELDS = (
    "block", "condition", "metric", "nCal", "focal", "comparator", "unit",
    "nUnits", "nValidPairs", "meanFocal", "meanComparator", "meanDiff",
    "sdDiff", "tLow", "tHigh", "bootLow", "bootHigh", "favoursFocal",
    "ratio", "ratioLow", "ratioHigh",
)


def _percentile_interval(values: np.ndarray, level: float) -> tuple[float, float]:
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.nan, np.nan
    tail = 50 * (1 - level)
    lo, hi = np.percentile(values, [tail, 100 - tail])
    return float(lo), float(hi)


def _safe_ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(denominator > 0, numerator / denominator, np.nan)


def primary_contrasts(path: Path, n_boot: int, level: float) -> list[dict]:
    rows = []
    with np.load(path) as data:
        sizes = [int(n) for n in data["calibrationSizes"]]
        for metric in PRIMARY_METRICS:
            values = data[f"results__{metric}"]  # (systems, sizes, models)
            for ci, n_cal in enumerate(sizes):
                for focal, comparator in PRIMARY_CONTRASTS:
                    a = values[:, ci, PRIMARY_MODELS[focal]]
                    b = values[:, ci, PRIMARY_MODELS[comparator]]
                    valid = np.isfinite(a) & np.isfinite(b)
                    a, b = a[valid], b[valid]
                    n = a.size
                    row = dict(
                        block="primary", condition="primary", metric=metric,
                        nCal=n_cal, focal=focal, comparator=comparator,
                        unit="system", nUnits=n, nValidPairs=n,
                    )
                    if n == 0:
                        rows.append(row)
                        continue
                    diff = a - b
                    rng = keyed_rng("paired_contrasts", "primary", metric, n_cal,
                                    focal, comparator)
                    idx = rng.integers(0, n, size=(n_boot, n))
                    boot_diff = diff[idx].mean(axis=1)
                    boot_ratio = _safe_ratio(b[idx].mean(axis=1), a[idx].mean(axis=1))
                    row.update(
                        meanFocal=a.mean(), meanComparator=b.mean(),
                        meanDiff=diff.mean(),
                        sdDiff=diff.std(ddof=1) if n > 1 else np.nan,
                        favoursFocal=f"{int(np.sum(diff < 0))}/{n}",
                        ratio=float(_safe_ratio(np.array(b.mean()), np.array(a.mean()))),
                    )
                    row["bootLow"], row["bootHigh"] = _percentile_interval(boot_diff, level)
                    row["ratioLow"], row["ratioHigh"] = _percentile_interval(boot_ratio, level)
                    rows.append(row)
    return rows


def _read_robustness(path: Path, condition: str) -> dict:
    """Return {(seed, size, model): {subject: {metric: value}}}."""
    table: dict = defaultdict(dict)
    with Path(path).open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["condition"] != condition:
                continue
            key = (int(row["trainingSeed"]), int(row["calibrationSize"]), row["model"])
            subject = int(row["subject"])
            if subject in table[key]:
                raise ValueError(f"duplicate row for {key}, subject {subject}")
            table[key][subject] = {
                m: float(row[m]) if row.get(m, "") != "" else np.nan
                for m in ROBUSTNESS_METRICS if m in row
            }
    return table


def robustness_contrasts(path: Path, condition: str, n_boot: int, level: float) -> list[dict]:
    table = _read_robustness(path, condition)
    seeds = sorted({k[0] for k in table})
    sizes = sorted({k[1] for k in table})
    models = {k[2] for k in table}
    rows = []
    for metric in ROBUSTNESS_METRICS:
        for n_cal in sizes:
            for focal, comparator in ROBUSTNESS_CONTRASTS:
                if focal not in models or comparator not in models:
                    continue
                run_diff, run_a, run_b, pairs = [], [], [], 0
                for seed in seeds:
                    fa = table.get((seed, n_cal, focal), {})
                    fb = table.get((seed, n_cal, comparator), {})
                    subjects = sorted(set(fa) & set(fb))
                    a = np.array([fa[s].get(metric, np.nan) for s in subjects])
                    b = np.array([fb[s].get(metric, np.nan) for s in subjects])
                    valid = np.isfinite(a) & np.isfinite(b)
                    if not valid.any():
                        continue
                    pairs += int(valid.sum())
                    run_a.append(a[valid].mean())
                    run_b.append(b[valid].mean())
                    run_diff.append((a[valid] - b[valid]).mean())
                run_a, run_b, run_diff = map(np.array, (run_a, run_b, run_diff))
                r = run_diff.size
                row = dict(
                    block="runs", condition=condition, metric=metric, nCal=n_cal,
                    focal=focal, comparator=comparator, unit="run",
                    nUnits=r, nValidPairs=pairs,
                )
                if r == 0:
                    rows.append(row)
                    continue
                row.update(
                    meanFocal=run_a.mean(), meanComparator=run_b.mean(),
                    meanDiff=run_diff.mean(),
                    favoursFocal=f"{int(np.sum(run_diff < 0))}/{r}",
                    ratio=float(_safe_ratio(np.array(run_b.mean()), np.array(run_a.mean()))),
                )
                if r > 1:
                    sd = run_diff.std(ddof=1)
                    half = stats.t.ppf(0.5 + level / 2, r - 1) * sd / np.sqrt(r)
                    row.update(sdDiff=sd, tLow=run_diff.mean() - half,
                               tHigh=run_diff.mean() + half)
                    rng = keyed_rng("paired_contrasts", "runs", condition, metric,
                                    n_cal, focal, comparator)
                    idx = rng.integers(0, r, size=(n_boot, r))
                    row["bootLow"], row["bootHigh"] = _percentile_interval(
                        run_diff[idx].mean(axis=1), level)
                    row["ratioLow"], row["ratioHigh"] = _percentile_interval(
                        _safe_ratio(run_b[idx].mean(axis=1), run_a[idx].mean(axis=1)),
                        level)
                rows.append(row)
    return rows


def distribution_rows(primary: Path | None, robustness: Path | None,
                      condition: str) -> list[dict]:
    """Descriptive mean, median and quartiles per metric, size and model.

    Primary run: over its held-out systems. Repeated runs: over all system-level
    values pooled across runs. NaNs are excluded and the count reported.
    """
    rows = []

    def add(block, cond, metric, n_cal, model, values):
        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values)]
        row = dict(block=block, condition=cond, metric=metric, nCal=n_cal,
                   model=model, n=values.size)
        if values.size:
            q1, med, q3 = np.percentile(values, [25, 50, 75])
            row.update(mean=values.mean(), median=med, q1=q1, q3=q3)
        rows.append(row)

    if primary is not None and Path(primary).exists():
        with np.load(primary) as data:
            sizes = [int(n) for n in data["calibrationSizes"]]
            for metric in PRIMARY_METRICS:
                values = data[f"results__{metric}"]
                for ci, n_cal in enumerate(sizes):
                    for model, m in PRIMARY_MODELS.items():
                        add("primary", "primary", metric, n_cal, model, values[:, ci, m])
    if robustness is not None:
        table = _read_robustness(robustness, condition)
        sizes = sorted({k[1] for k in table})
        models = sorted({k[2] for k in table})
        for metric in ROBUSTNESS_METRICS:
            for n_cal in sizes:
                for model in models:
                    pooled = [v.get(metric, np.nan)
                              for (seed, size, mo), per in table.items()
                              if size == n_cal and mo == model for v in per.values()]
                    if pooled:
                        add("runs", condition, metric, n_cal, model, pooled)
    return rows


def write_distribution(rows: list[dict], output_dir: Path, tag: str) -> None:
    fields = ("block", "condition", "metric", "nCal", "model", "n",
              "mean", "median", "q1", "q3")
    path = output_dir / f"distribution_summary{tag}.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fields})
    print(f"Wrote {path} ({len(rows)} rows)")


def _fmt(value, digits=3) -> str:
    if value is None or value == "" or (isinstance(value, float) and not np.isfinite(value)):
        return "-"
    if isinstance(value, (int, np.integer)):
        return str(value)
    if isinstance(value, str):
        return value
    return f"{value:.{digits}f}"


def write_outputs(rows: list[dict], output_dir: Path, level: float) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "paired_contrasts.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in FIELDS})

    pct = int(round(100 * level))
    lines = [
        "# Paired model contrasts",
        "",
        "Generated by `paired_contrasts.py`. Errors: a negative",
        "difference and a ratio above one favour the focal model.",
        "",
    ]
    for block, title, unit_note in (
        ("primary", "Primary run (unit: held-out system)",
         "Bootstrap over systems; conditional on the primary pretrained models."),
        ("runs", "Repeated runs (unit: independent run)",
         "t and bootstrap intervals over run-level paired differences; "
         "'favours' counts runs, descriptively."),
    ):
        subset = [r for r in rows if r["block"] == block]
        if not subset:
            continue
        lines += [f"## {title}", "", unit_note, ""]
        lines += [
            f"| metric | n | focal vs comparator | units | focal | comparator | diff "
            f"| {pct}% t | {pct}% boot | favours | ratio | {pct}% ratio |",
            "|---|---:|---|---:|---:|---:|---:|---|---|---:|---:|---|",
        ]
        for r in subset:
            if block == "primary" and r["nCal"] not in (2, 3, 5, 8, 20, 100):
                continue
            t_int = (f"{_fmt(r.get('tLow'))} to {_fmt(r.get('tHigh'))}"
                     if r.get("tLow") is not None else "-")
            lines.append(
                f"| {r['metric']} | {r['nCal']} | {r['focal']} vs {r['comparator']} "
                f"| {r['nUnits']} | {_fmt(r.get('meanFocal'))} "
                f"| {_fmt(r.get('meanComparator'))} | {_fmt(r.get('meanDiff'))} "
                f"| {t_int} | {_fmt(r.get('bootLow'))} to {_fmt(r.get('bootHigh'))} "
                f"| {_fmt(r.get('favoursFocal'))} | {_fmt(r.get('ratio'), 2)} "
                f"| {_fmt(r.get('ratioLow'), 2)} to {_fmt(r.get('ratioHigh'), 2)} |"
            )
        lines.append("")
    (output_dir / "paired_contrasts.md").write_text("\n".join(lines))
    print(f"Wrote {csv_path} and paired_contrasts.md ({len(rows)} contrasts)")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--primary", type=Path, default=DEFAULT_PRIMARY,
                        help="primary results npz; pass 'none' to skip")
    parser.add_argument("--robustness", type=Path, default=None,
                        help="subject-level robustness CSV (optional)")
    parser.add_argument("--condition", default="core")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--bootstrap", type=int, default=10_000)
    parser.add_argument("--level", type=float, default=0.95)
    args = parser.parse_args(argv)
    if str(args.primary).lower() == "none":
        args.primary = None

    rows = []
    if args.primary and Path(args.primary).exists():
        rows += primary_contrasts(args.primary, args.bootstrap, args.level)
    if args.robustness:
        rows += robustness_contrasts(args.robustness, args.condition,
                                     args.bootstrap, args.level)
    if not rows:
        raise SystemExit("no inputs found")
    write_outputs(rows, args.output_dir, args.level)
    write_distribution(
        distribution_rows(args.primary, args.robustness, args.condition),
        args.output_dir, "",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
