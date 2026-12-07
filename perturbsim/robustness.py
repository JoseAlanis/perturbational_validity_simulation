"""Robustness analyses for the bistable-system experiment.

Every random stream here is keyed by the run seed and by what it is for (see
`seeding.py`), never by a list position or by how many draws preceded it.
Consequences: the passive and perturbational models of a run are identical
whether or not the identification ablations are trained alongside them; a
calibration set depends on its actual size, not on where that size sits in the
requested list; and two conditions run at the same seed share populations,
participants, calibration pools and evaluation innovations, so they form
matched pairs. Calibration and evaluation keys never include the model, so all
models of a run see the same calibration samples and the same innovations.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import Config, NetConfig, OptConfig
from .dynamics import (
    Dataset,
    Scale,
    drift_targets,
    generate_population_dataset_regime,
    initial_state_from_params,
    sample_subject_parameters,
    simulate_ensemble,
    simulate_calibration_episodes,
    standardise,
    true_drift,
    true_drift_fn,
    true_potential,
)
from .evaluate import sample_calibration_indices
from .metrics import (
    boundary_fraction,
    landscape_features,
    mean_response_js_divergence,
    recover_potential,
)
from .model import (
    adapt_embedding,
    adapt_full_model,
    fit_cubic_scratch_model,
    fit_scratch_mlp,
    initialise_shared_model,
    cubic_drift_fn,
    physical_dataset,
    scratch_mlp_drift_fn,
    shared_drift_fn,
    train_shared_model,
)
from .seeding import keyed_rng, keyed_seed

REGIMES = ("passive", "state_coverage", "input_excitation", "perturbational")
MODEL_LABELS = {
    "scratch": "Cubic scratch",
    "scratch_mlp": "MLP from scratch",
    "passive_frozen": "Passive, embedding only",
    "passive_full": "Passive, full adaptation",
    "state_coverage": "State coverage only",
    "input_excitation": "Input excitation only",
    "perturbational": "Perturbational",
}
METRICS = (
    "landscapeRMSE",
    "flowRMSE",
    "responseJSInterpolation",
    "responseJSExtrapolation",
    "transitionProbabilityErrorInterpolation",
    "transitionProbabilityErrorExtrapolation",
)
#: Per-row description of the calibration set (share of samples with
#: |u| > 0.15) and of the pool it was drawn from (state coverage relative to
#: the true saddle: left basin, within 0.15 of the saddle, right basin).
CALIBRATION_COLUMNS = (
    "calibrationPerturbedFraction",
    "poolLeftFraction",
    "poolNearSaddleFraction",
    "poolRightFraction",
)
#: Every simulated ensemble behind a row: one per (stochastic metric, pulse).
ENSEMBLES = tuple(
    f"{kind}{pulse}"
    for pulse in ("Interpolation", "Extrapolation")
    for kind in ("Response", "Transition")
)
#: Per-row state-boundary diagnostics, kept separate for each ensemble so that
#: clipping under the out-of-support pulse is never confused with clipping
#: under the calibration-held-out pulse: the largest |x| reached by the model,
#: the fraction of its simulated states on the boundary, and the largest |x|
#: reached by the true system in the paired ensemble.
DIAGNOSTICS = tuple(
    f"{quantity}{ensemble}"
    for ensemble in ENSEMBLES
    for quantity in ("maxAbsState", "boundaryFraction", "trueMaxAbsState")
)


@dataclass(frozen=True)
class RobustnessCondition:
    """One pretraining and evaluation configuration."""

    name: str
    cfg: Config
    net: NetConfig
    opt: OptConfig


def _calibration_data(
    p, cfg: Config, subject_index: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calibration pool of one held-out system under the configured input mode.

    Targets follow ``cfg.target_mode``; finite differences are taken within
    each episode, aligned to ``(x_t, u_t)``, before the episodes are joined.
    """
    rng = keyed_rng(cfg.seed, "calibration_episodes", subject_index)
    states, inputs = simulate_calibration_episodes(p, cfg, rng)
    return (
        np.concatenate([x[:-1] for x in states]),
        np.concatenate([u[:-1] for u in inputs]),
        np.concatenate([drift_targets(x, u, p, cfg) for x, u in zip(states, inputs)]),
    )


def _paired_ensembles(
    truth_fn, model_fn, amplitude: float, p, cfg: Config, subject_index: int,
    purpose: str,
) -> tuple[np.ndarray, np.ndarray]:
    """True and model ensembles under one pulse, with shared innovations."""
    u = cfg.pulse_input(amplitude)
    initial = initial_state_from_params(p)
    seed = keyed_seed(cfg.seed, purpose, subject_index)
    truth = simulate_ensemble(
        truth_fn, u, cfg, initial, cfg.distribution_replicates, p.sigma, seed
    )
    model = simulate_ensemble(
        model_fn, u, cfg, initial, cfg.distribution_replicates, p.sigma, seed
    )
    return truth, model


def _score_model(
    model_fn, p, cfg: Config, subject_index: int, extrapolation_amplitude: float
) -> dict[str, float]:
    x_grid = cfg.x_grid
    truth_fn = true_drift_fn(p)
    true_v = true_potential(x_grid, p)
    true_v -= true_v.min()
    estimated_v = recover_potential(model_fn, x_grid)
    flow_x, flow_u = np.meshgrid(x_grid, cfg.flow_input_grid, indexing="ij")
    true_flow = true_drift(flow_x, flow_u, p)
    estimated_flow = model_fn(flow_x.ravel(), flow_u.ravel()).reshape(flow_x.shape)
    saddle = landscape_features(x_grid, true_v).saddle_x

    scores = {
        "landscapeRMSE": float(np.sqrt(np.mean((estimated_v - true_v) ** 2))),
        "flowRMSE": float(np.sqrt(np.mean((estimated_flow - true_flow) ** 2))),
    }
    def record_boundary(ensemble: str, truth: np.ndarray, model: np.ndarray) -> None:
        scores[f"maxAbsState{ensemble}"] = float(np.max(np.abs(model)))
        scores[f"boundaryFraction{ensemble}"] = boundary_fraction(model, cfg.state_clip)
        scores[f"trueMaxAbsState{ensemble}"] = float(np.max(np.abs(truth)))

    for label, amplitude in (
        ("Interpolation", cfg.test_pulse_amplitude),
        ("Extrapolation", extrapolation_amplitude),
    ):
        truth, model = _paired_ensembles(
            truth_fn, model_fn, amplitude, p, cfg, subject_index,
            f"response_ensemble_{label.lower()}",
        )
        scores[f"responseJS{label}"] = mean_response_js_divergence(
            truth, model, cfg.density_edges,
            cfg.response_eval_stride, cfg.density_pseudo_count,
        )
        record_boundary(f"Response{label}", truth, model)

        # Transition outcome from the final sample, against the true saddle.
        truth, model = _paired_ensembles(
            truth_fn, model_fn, amplitude, p, cfg, subject_index,
            f"transition_ensemble_{label.lower()}",
        )
        scores[f"transitionProbabilityError{label}"] = float(abs(
            np.mean(truth[-1] > saddle) - np.mean(model[-1] > saddle)
        ))
        record_boundary(f"Transition{label}", truth, model)

    return {key: scores[key] for key in (*METRICS, *DIAGNOSTICS)}


def run_condition(
    condition: RobustnessCondition,
    calibration_sizes: tuple[int, ...],
    include_ablations: bool = True,
    verbose: bool = True,
) -> list[dict]:
    """Run one robustness condition and return subject-level metric rows."""
    cfg, net, opt = condition.cfg, condition.net, condition.opt
    if opt.scratch_mlp_epochs <= 0:
        raise ValueError(
            "OptConfig.scratch_mlp_epochs is unset; fix it from pilot_scratch_mlp.py"
        )
    train_params = sample_subject_parameters(
        cfg.train_subjects, cfg, keyed_rng(cfg.seed, "train_parameters")
    )

    regimes = REGIMES if include_ablations else ("passive", "perturbational")
    datasets = {
        regime: generate_population_dataset_regime(
            train_params, cfg.train_steps_per_subject, cfg, regime,
            keyed_rng(cfg.seed, "population_data", regime),
        )
        for regime in regimes
    }

    scale = Scale.from_dataset(datasets["perturbational"])
    datasets = {name: standardise(data, scale) for name, data in datasets.items()}
    # One initialisation shared by every regime of the run; one minibatch
    # stream per regime, so training one regime never shifts another's order.
    base_model = initialise_shared_model(
        net, cfg.train_subjects, keyed_rng(cfg.seed, "initialisation")
    )
    models = {}
    for regime in regimes:
        if verbose:
            print(f"  training {regime}", flush=True)
        models[regime] = train_shared_model(
            base_model, datasets[regime], opt, regime,
            keyed_rng(cfg.seed, "training", regime), verbose=False,
        )

    test_params = sample_subject_parameters(
        cfg.test_subjects, cfg, keyed_rng(cfg.seed, "test_parameters")
    )
    extrapolation_amplitude = max(3.0, 1.25 * max(abs(v) for v in cfg.train_pulse_amplitude_range))
    rows = []

    for subject_index, p in enumerate(test_params, start=1):
        all_x, all_u, all_y = _calibration_data(p, cfg, subject_index)
        true_v = true_potential(cfg.x_grid, p)
        saddle = landscape_features(cfg.x_grid, true_v - true_v.min()).saddle_x
        pool_coverage = {
            "poolLeftFraction": float(np.mean(all_x < saddle - 0.15)),
            "poolNearSaddleFraction": float(np.mean(np.abs(all_x - saddle) <= 0.15)),
            "poolRightFraction": float(np.mean(all_x > saddle + 0.15)),
        }
        for requested in calibration_sizes:
            n_cal = min(requested, all_x.size)
            idx = sample_calibration_indices(
                all_u, n_cal, cfg.cal_perturbed_fraction,
                keyed_seed(cfg.seed, "calibration_indices", subject_index, n_cal, 0),
                cfg.cal_sampling,
            )
            perturbed_share = float(np.mean(np.abs(all_u[idx]) > 0.15))
            cal = standardise(
                Dataset(
                    x=all_x[idx], u=all_u[idx], y=all_y[idx],
                    subject=np.zeros(idx.size, dtype=int),
                ),
                scale,
            )
            beta = fit_cubic_scratch_model(cal)
            drift_fns = {"scratch": cubic_drift_fn(beta)}
            # Same architecture fitted from random initialisation on this
            # calibration set alone, in physical coordinates: its own dataset,
            # never the population-scaled one above, and its own keyed stream.
            mlp, mlp_embedding, _ = fit_scratch_mlp(
                net,
                physical_dataset(all_x[idx], all_u[idx], all_y[idx]),
                opt,
                keyed_rng(cfg.seed, "scratch_mlp_initialisation", subject_index, n_cal, 0),
            )
            drift_fns["scratch_mlp"] = scratch_mlp_drift_fn(mlp, mlp_embedding)
            for regime, model in models.items():
                embedding = adapt_embedding(model, cal, opt)
                label = f"{regime}_frozen" if regime == "passive" else regime
                drift_fns[label] = shared_drift_fn(model, embedding, scale)
            full_model, full_embedding = adapt_full_model(models["passive"], cal, opt)
            drift_fns["passive_full"] = shared_drift_fn(
                full_model, full_embedding, scale
            )

            for model_name, drift_fn in drift_fns.items():
                scores = _score_model(
                    drift_fn, p, cfg, subject_index, extrapolation_amplitude
                )
                rows.append({
                    "condition": condition.name,
                    "trainingSeed": cfg.seed,
                    "subject": subject_index,
                    "calibrationSize": n_cal,
                    "model": model_name,
                    "extrapolationAmplitude": extrapolation_amplitude,
                    "calibrationPerturbedFraction": perturbed_share,
                    **pool_coverage,
                    **scores,
                })
        if verbose:
            print(f"  evaluated subject {subject_index}/{cfg.test_subjects}", flush=True)
    return rows


def write_rows(rows: list[dict], path: Path) -> Path:
    """Write subject-level robustness results as CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def expected_models(include_ablations: bool) -> tuple[str, ...]:
    """Model labels written for every (system, size) of one run."""
    regimes = REGIMES if include_ablations else ("passive", "perturbational")
    labels = [f"{r}_frozen" if r == "passive" else r for r in regimes]
    return ("scratch", "scratch_mlp", *labels, "passive_full")


def summarise_rows(rows: list[dict], state_clip: float = Config().state_clip) -> list[dict]:
    """Summarise subject-level results within each training run."""
    groups = {}
    for row in rows:
        key = (
            row["condition"], row["trainingSeed"],
            row["calibrationSize"], row["model"],
        )
        groups.setdefault(key, []).append(row)

    summary = []
    for key, group in sorted(groups.items()):
        item = dict(zip(("condition", "trainingSeed", "calibrationSize", "model"), key))
        for metric in METRICS:
            values = np.array([row[metric] for row in group], dtype=float)
            item[f"{metric}Mean"] = float(np.mean(values))
            item[f"{metric}SEM"] = float(np.std(values, ddof=1) / np.sqrt(values.size))
            # Distribution summaries, descriptive, for every model and size.
            q1, median, q3 = np.percentile(values, [25, 50, 75])
            item[f"{metric}Median"] = float(median)
            item[f"{metric}Q1"] = float(q1)
            item[f"{metric}Q3"] = float(q3)
        if all(f"maxAbsState{e}" in row for e in ENSEMBLES for row in group):
            item["systems"] = len(group)
            for ensemble in ENSEMBLES:
                for prefix, column in (("boundaryHitCount", "maxAbsState"),
                                       ("trueBoundaryHitCount", "trueMaxAbsState")):
                    reached = np.array([row[f"{column}{ensemble}"] for row in group],
                                       dtype=float)
                    item[f"{prefix}{ensemble}"] = int(np.sum(reached >= state_clip))
        summary.append(item)
    return summary
