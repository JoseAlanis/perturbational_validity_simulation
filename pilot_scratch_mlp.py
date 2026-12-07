#!/usr/bin/env python3
"""Convergence pilot that fixes the training budget of the scratch MLP.

The budget is chosen from calibration loss only. No evaluation metric is
computed here, so the choice cannot be tuned towards the reported results.

Design, fixed before running:

* Pilot seed 1001, used for nothing else; analysis runs must not use it.
* Both target modes (analytical drift and finite differences), calibration
  sizes 2, 3, 5, 8 and 20, the 20 held-out systems of the pilot seed, with
  calibration pools, indices and initialisations drawn from the same keyed
  streams the robustness runner uses.
* Each fit runs for T_MAX full-batch epochs with the production optimiser
  (Adam at ``full_adaptation_learning_rate``, the same regularisation and
  gradient clipping), recording the training objective every 10 epochs.

Two convergence criteria are computed and reported. For each fit let
R = L(0) - min L be the reduction achieved within the window.

* Raw-loss criterion: T99 is the first recorded epoch after which the raw
  loss stays within 0.01 R of its minimum, and a fit counts as plateaued if
  the raw loss stays within that band over the last 20% of the window.
* Best-so-far criterion: the same rule applied to the lowest loss reached so
  far, which is the loss of the model that `fit_scratch_mlp` returns, because
  it keeps its lowest-loss iterate.

The budget is the largest T99 of the best-so-far criterion over all fits,
rounded up to a multiple of 500 epochs. Full-batch Adam on a few points shows
transient loss spikes long after the loss has reached its floor, and the
raw-loss criterion counts such fits as not plateaued although they have
converged. If any fit fails the best-so-far plateau check, no budget is set.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from perturbsim import Config, NetConfig, OptConfig
from perturbsim.dynamics import sample_subject_parameters
from perturbsim.evaluate import sample_calibration_indices
from perturbsim.model import fit_scratch_mlp, physical_dataset
from perturbsim.robustness import _calibration_data
from perturbsim.seeding import keyed_rng, keyed_seed

PILOT_SEED = 1001
SIZES = (2, 3, 5, 8, 20)
MODES = ("trueDrift", "finiteDifference")
LOSS_EVERY = 10
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "results" / "scratch_mlp_pilot"


def _fit(task):
    mode, subject, n_cal, t_max = task
    cfg = Config(seed=PILOT_SEED, target_mode=mode)
    params = sample_subject_parameters(
        cfg.test_subjects, cfg, keyed_rng(cfg.seed, "test_parameters"))
    p = params[subject - 1]
    all_x, all_u, all_y = _calibration_data(p, cfg, subject)
    idx = sample_calibration_indices(
        all_u, n_cal, cfg.cal_perturbed_fraction,
        keyed_seed(cfg.seed, "calibration_indices", subject, n_cal, 0))
    cal = physical_dataset(all_x[idx], all_u[idx], all_y[idx])
    _, _, history = fit_scratch_mlp(
        NetConfig(), cal, OptConfig(),
        keyed_rng(cfg.seed, "scratch_mlp_initialisation", subject, n_cal, 0),
        epochs=t_max, loss_every=LOSS_EVERY)
    return mode, subject, n_cal, history


def assess(history: np.ndarray, t_max: int) -> dict:
    epochs = np.append(np.arange(0, t_max, LOSS_EVERY), t_max)
    l_min = float(history.min())
    reduction = float(history[0] - l_min)
    band = l_min + 0.01 * reduction
    tail = epochs >= 0.8 * t_max
    # Raw-loss criterion. If the last recorded checkpoint is
    # itself above the band (a terminal spike), the raw criterion was not
    # reached within the window; reported as None.
    above = np.flatnonzero(history > band)
    if not above.size:
        t99_raw = 0
    elif above[-1] == history.size - 1:
        t99_raw = None
    else:
        t99_raw = int(epochs[above[-1] + 1])
    # Best-so-far loss, i.e. the loss of the returned iterate.
    best = np.minimum.accumulate(history)
    t99 = int(epochs[np.argmax(best <= band)])
    return {
        "L0": float(history[0]), "Lmin": l_min, "reduction": reduction,
        "T99raw": t99_raw, "plateauedRaw": bool(np.all(history[tail] <= band)),
        "T99": t99, "plateaued": bool(np.all(best[tail] <= band)),
        "spikeShare": float(np.mean(history[len(history) // 2:]
                                    > 2 * best[len(history) // 2:])),
    }


def _raw_max(rows: list[dict]) -> str:
    values = [r["T99raw"] for r in rows]
    if any(v is None for v in values):
        return f"not reached ({sum(v is None for v in values)})"
    return str(max(values))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--t-max", type=int, default=40_000)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    tasks = [(m, s, n, args.t_max) for m in MODES for n in SIZES for s in range(1, 21)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(_fit, tasks))

    rows, curves = [], {}
    for mode, subject, n_cal, history in results:
        rows.append({"mode": mode, "nCal": n_cal, "system": subject,
                     **assess(history, args.t_max)})
        curves[f"{mode}_{n_cal}_{subject}"] = history
    np.savez_compressed(out / "pilot_curves.npz", **curves)

    plateaued = all(r["plateaued"] for r in rows)
    t99_max = max(r["T99"] for r in rows)
    budget = int(np.ceil(t99_max / 500) * 500) if plateaued else None
    with (out / "pilot_fits.csv").open("w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    lines = ["# Scratch MLP convergence pilot", "",
             f"Pilot seed {PILOT_SEED}; window {args.t_max} epochs; "
             f"{len(rows)} fits; rules in `pilot_scratch_mlp.py`.", "",
             "Best-so-far criterion, which sets the budget. The raw-loss criterion is "
             "in the last two columns.", "",
             "| target | n_cal | T99 median | T99 90th pct | T99 max | plateaued "
             "| raw T99 max | raw plateaued |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for mode in MODES:
        for n in SIZES:
            sel = [r for r in rows if r["mode"] == mode and r["nCal"] == n]
            t = np.array([r["T99"] for r in sel])
            lines.append(f"| {mode} | {n} | {np.median(t):.0f} | {np.percentile(t, 90):.0f} "
                         f"| {t.max()} | {sum(r['plateaued'] for r in sel)}/{len(sel)} "
                         f"| {_raw_max(sel)} "
                         f"| {sum(r['plateauedRaw'] for r in sel)}/{len(sel)} |")
    spikes = np.array([r["spikeShare"] for r in rows])
    lines += ["", f"Largest T99: {t99_max} epochs. All fits plateaued: {plateaued}.",
              f"Budget: {budget if budget is not None else 'not set (extend the window)'}",
              f"Raw-loss checkpoints in the second half more than twice the "
              f"best-so-far loss: mean share {spikes.mean():.4f}, largest {spikes.max():.4f}."]
    if budget is not None:
        epochs = np.append(np.arange(0, args.t_max, LOSS_EVERY), args.t_max)
        at = int(np.searchsorted(epochs, budget))
        realised = [(c[0] - np.minimum.accumulate(c)[at]) / (c[0] - c.min())
                    for c in curves.values()]
        lines.append(f"Share of the loss reduction recorded within the "
                     f"{args.t_max}-epoch pilot window (not a known optimum) realised "
                     f"by the returned iterate at the budget: minimum "
                     f"{min(realised):.4f}, median {np.median(realised):.4f}.")
    (out / "pilot_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=False)
    epochs = np.append(np.arange(0, args.t_max, LOSS_EVERY), args.t_max)
    for ax, mode in zip(axes, MODES):
        for n, color in zip(SIZES, plt.cm.viridis(np.linspace(0, 0.9, len(SIZES)))):
            stack = np.array([curves[f"{mode}_{n}_{s}"] for s in range(1, 21)])
            rel = (stack - stack.min(axis=1, keepdims=True)) / (
                stack[:, :1] - stack.min(axis=1, keepdims=True))
            best = np.minimum.accumulate(stack, axis=1)
            rel_best = (best - stack.min(axis=1, keepdims=True)) / (
                stack[:, :1] - stack.min(axis=1, keepdims=True))
            ax.plot(epochs, np.median(rel_best, axis=0), color=color, label=f"n = {n}")
            ax.plot(epochs, rel_best.max(axis=0), color=color, lw=0.6, ls=":")
        if budget is not None:
            ax.axvline(budget, color="k", lw=0.8, ls="--")
        ax.axhline(0.01, color="grey", lw=0.6)
        ax.set_yscale("log"); ax.set_xscale("log")
        ax.set_ylim(1e-4, 2)
        ax.set_title(f"{mode}: best-so-far, (L - min L) / (L0 - min L)")
        ax.set_xlabel("epoch")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "pilot_curves.png", dpi=120)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
