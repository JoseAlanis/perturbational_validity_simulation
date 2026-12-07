#!/usr/bin/env python3
"""Numerical and behavioral checks for the simulation package."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from perturbsim.config import Config, NetConfig, OptConfig
from perturbsim.dynamics import (
    Dataset,
    Scale,
    SubjectParams,
    is_bistable,
    sample_subject_parameters,
    generate_population_dataset_regime,
    initial_state_from_params,
    rollout,
    simulate_ensemble,
    simulate_subject,
    standardise,
    true_drift,
    true_drift_fn,
    true_potential,
)
from perturbsim.metrics import (
    basin_transition,
    boundary_fraction,
    cumulative_trapezoid,
    ensemble_band,
    js_divergence,
    kl_divergence,
    landscape_features,
    matched_attractor_error,
    recover_potential,
    transition_probability_curve,
)
from perturbsim.model import (
    _shared_loss_and_gradients,
    adapt_embedding,
    adapt_full_model,
    fit_cubic_scratch_model,
    initialise_shared_model,
    shared_drift_fn,
)

from perturbsim.dynamics import drift_targets
from perturbsim.seeding import keyed_rng, keyed_seed

CFG = Config()
FAILURES: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    status = "ok  " if condition else "FAIL"
    print(f"[{status}] {name}{'  ' + detail if detail else ''}")
    if not condition:
        FAILURES.append(name)


def test_potential_matches_drift() -> None:
    """f(x, 0) = -dV/dx, so integrating the drift must recover the potential."""
    p = SubjectParams(a=1.0, c=1.1, d=0.12, b=1.0, sigma=0.14)
    x = CFG.x_grid

    v_true = true_potential(x, p)
    v_true = v_true - v_true.min()
    v_recovered = recover_potential(true_drift_fn(p), x)

    err = np.max(np.abs(v_recovered - v_true))
    check("potential recovered from drift", err < 1e-4, f"max error {err:.2e}")


def test_cumulative_trapezoid() -> None:
    x = np.linspace(0, 3, 501)
    y = np.sin(x)
    integral = cumulative_trapezoid(y, x)
    exact = 1 - np.cos(x)
    check(
        "cumulative_trapezoid matches the analytic integral",
        np.max(np.abs(integral - exact)) < 1e-5,
    )
    check("cumulative_trapezoid starts at zero", integral[0] == 0.0)


def test_landscape_features() -> None:
    """A symmetric double well has minima at +-sqrt(c/a) and a saddle at zero."""
    p = SubjectParams(a=1.0, c=1.0, d=0.0, b=1.0, sigma=0.14)
    x = CFG.x_grid
    v = true_potential(x, p)
    v = v - v.min()

    features = landscape_features(x, v)
    expected = np.array([-1.0, 1.0])

    check(
        "landscape_features locates both minima",
        np.allclose(np.sort(features.minima_x), expected, atol=5e-3),
        f"found {np.sort(features.minima_x)}",
    )
    check("landscape_features locates the saddle", abs(features.saddle_x) < 5e-3)
    check(
        "barrier height matches the analytic value",
        abs(features.barrier - 0.25) < 1e-3,
        f"got {features.barrier:.4f}",
    )


def test_matched_attractor_error() -> None:
    check(
        "attractor error is zero for identical sets",
        matched_attractor_error(np.array([-1.0, 1.0]), np.array([1.0, -1.0])) == 0.0,
    )
    check(
        "attractor error penalises a missing attractor",
        matched_attractor_error(np.array([-1.0]), np.array([-1.0, 1.0])) == 0.5,
    )


def test_divergences() -> None:
    rng = np.random.default_rng(0)
    p = rng.random(40)
    p /= p.sum()
    q = rng.random(40)
    q /= q.sum()

    check("KL of a distribution with itself is zero", abs(kl_divergence(p, p)) < 1e-12)
    check("JS of a distribution with itself is zero", abs(js_divergence(p, p)) < 1e-12)
    check("JS is symmetric", abs(js_divergence(p, q) - js_divergence(q, p)) < 1e-12)
    check("JS is bounded by log 2", js_divergence(p, q) <= np.log(2) + 1e-12)


def test_percentile_convention() -> None:
    """Hazen percentiles place sorted values at ``(i - 0.5) / n``."""
    x = np.arange(1.0, 11.0).reshape(1, 10)  # 1..10
    _, lo, hi = ensemble_band(x)
    # Hazen percentiles clamp at the ends: p5 of 1..10 is 1, p95 is 10.
    check("5th percentile clamps to the lowest value", abs(lo[0] - 1.0) < 1e-12, f"got {lo[0]}")
    check("95th percentile clamps to the highest value", abs(hi[0] - 10.0) < 1e-12, f"got {hi[0]}")

    # The Hazen 25th percentile interpolates halfway between the first two values.
    y = np.arange(1.0, 5.0).reshape(1, 4)  # p25 of 1..4 is 1.5
    q = np.percentile(y, 25, axis=1, method="hazen")
    check("interior percentile interpolates", abs(q[0] - 1.5) < 1e-12, f"got {q[0]}")


def test_shared_gradients() -> None:
    """Hand-written gradients must agree with central finite differences."""
    rng = np.random.default_rng(7)
    net = NetConfig()
    opt = OptConfig()
    model = initialise_shared_model(net, 4, rng)

    n = 32
    x = rng.standard_normal(n)
    u = rng.standard_normal(n)
    y = rng.standard_normal(n)
    subjects = rng.integers(0, 4, n)

    _, grads = _shared_loss_and_gradients(model, x, u, y, subjects, opt)

    step = 1e-6
    worst = 0.0
    for name in ("W1", "b1", "W2", "b2", "W3", "b3", "E"):
        param = getattr(model, name)
        flat = np.asarray(param).ravel()
        for k in rng.choice(flat.size, size=min(6, flat.size), replace=False):
            original = flat[k]

            flat[k] = original + step
            loss_plus, _ = _shared_loss_and_gradients(model, x, u, y, subjects, opt)
            flat[k] = original - step
            loss_minus, _ = _shared_loss_and_gradients(model, x, u, y, subjects, opt)
            flat[k] = original

            numeric = (loss_plus - loss_minus) / (2 * step)
            analytic = np.asarray(grads[name]).ravel()[k]
            worst = max(worst, abs(numeric - analytic))

    check("analytic gradients match finite differences", worst < 1e-6, f"max |diff| {worst:.2e}")


def test_embedding_adaptation_recovers_a_known_subject() -> None:
    """Adapting on data generated at a known embedding should move towards it."""
    rng = np.random.default_rng(3)
    net = NetConfig()
    opt = OptConfig()
    model = initialise_shared_model(net, 1, rng)
    scale = Scale(0.0, 1.0, 0.0, 1.0, 0.0, 1.0)

    target = np.array([[0.8], [-0.4], [0.2]])
    x = rng.uniform(-1.5, 1.5, 200)
    u = rng.uniform(-2.0, 2.0, 200)
    y = shared_drift_fn(model, target, scale)(x, u)

    cal = standardise(Dataset(x=x, u=u, y=y, subject=np.zeros(x.size, int)), scale)
    estimate = adapt_embedding(model, cal, opt)

    residual = np.sqrt(
        np.mean((shared_drift_fn(model, estimate, scale)(x, u) - y) ** 2)
    )
    check(
        "embedding adaptation fits the generating drift",
        residual < 1e-2,
        f"residual RMSE {residual:.2e}",
    )


def test_full_adaptation_updates_a_copy() -> None:
    """Full adaptation should improve fit without changing the source model."""
    rng = np.random.default_rng(17)
    model = initialise_shared_model(NetConfig(), 1, rng)
    original = model.W1.copy()
    scale = Scale(0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
    x = rng.uniform(-1.5, 1.5, 200)
    u = rng.uniform(-2.0, 2.0, 200)
    p = SubjectParams(a=1.0, c=1.1, d=0.1, b=1.2, sigma=0.14)
    y = true_drift(x, u, p)
    cal = standardise(Dataset(x=x, u=u, y=y, subject=np.zeros(x.size, int)), scale)

    initial_e = np.zeros(model.embedding_dim)
    initial_error = np.sqrt(
        np.mean((shared_drift_fn(model, initial_e, scale)(x, u) - y) ** 2)
    )
    adapted, embedding = adapt_full_model(model, cal, OptConfig())
    adapted_error = np.sqrt(
        np.mean((shared_drift_fn(adapted, embedding, scale)(x, u) - y) ** 2)
    )

    check(
        "full adaptation improves calibration fit",
        adapted_error < initial_error,
        f"RMSE {initial_error:.2e} to {adapted_error:.2e}",
    )
    check("full adaptation preserves the source model", np.array_equal(model.W1, original))


def test_cubic_baseline_recovers_the_true_coefficients() -> None:
    """The scratch fit must be independent of population standardisation."""
    p = SubjectParams(a=1.0, c=1.05, d=0.1, b=1.2, sigma=0.14)
    scale = Scale(4.0, 2.5, -3.0, 0.4, 8.0, 3.0)

    rng = np.random.default_rng(11)
    x = rng.uniform(-1.8, 1.8, 500)
    u = rng.uniform(-2.0, 2.0, 500)
    y = true_drift(x, u, p)

    cal = standardise(Dataset(x=x, u=u, y=y, subject=np.zeros(x.size, int)), scale)
    beta = fit_cubic_scratch_model(cal)

    expected = np.array([p.d, p.c, 0.0, -p.a, p.b])  # [1, x, x^2, x^3, u]
    err = np.max(np.abs(beta - expected))
    check("cubic baseline recovers the true drift", err < 1e-3, f"max error {err:.2e}")


def test_identification_control_datasets() -> None:
    """Ablation datasets should isolate state coverage and input excitation."""
    cfg = Config(train_input_noise_sd=0.0)
    params = [SubjectParams(1.0, 1.0, 0.0, 1.0, 0.05) for _ in range(4)]
    state_data = generate_population_dataset_regime(
        params, 500, cfg, "state_coverage", np.random.default_rng(21)
    )
    input_data = generate_population_dataset_regime(
        params, 500, cfg, "input_excitation", np.random.default_rng(21)
    )

    check("state-coverage control has zero model input", np.all(state_data.u == 0))
    check("input-excitation control has varied model input", np.any(input_data.u != 0))
    expected = np.concatenate([
        true_drift(state_data.x[state_data.subject == s], 0.0, p)
        for s, p in enumerate(params)
    ])
    check("state-coverage targets are unforced drift", np.allclose(state_data.y, expected))


def test_rollout_matches_euler_maruyama_without_noise() -> None:
    p = SubjectParams(a=1.0, c=1.0, d=0.0, b=1.0, sigma=0.0)
    u = np.zeros(300)
    x0 = initial_state_from_params(p)

    trajectory = rollout(true_drift_fn(p), x0, u, CFG)
    ensemble = simulate_ensemble(true_drift_fn(p), u, CFG, x0, 3, 0.0, seed=1)

    check(
        "noise-free ensemble equals the deterministic rollout",
        np.allclose(ensemble[:, 0], trajectory),
    )
    check("unforced trajectory stays in its basin", not basin_transition(trajectory, 0.0))


def test_strong_pulse_causes_a_transition() -> None:
    """The held-out pulse must be able to drive the true system across the barrier."""
    p = SubjectParams(a=1.0, c=1.0, d=0.0, b=1.2, sigma=0.0)
    x0 = initial_state_from_params(p)

    weak = rollout(true_drift_fn(p), x0, CFG.pulse_input(0.2), CFG)
    strong = rollout(true_drift_fn(p), x0, CFG.pulse_input(CFG.test_pulse_amplitude), CFG)

    check("a weak pulse leaves the system in place", not basin_transition(weak, 0.0))
    check("the held-out pulse drives a transition", basin_transition(strong, 0.0))


def test_sampled_population_is_bistable() -> None:
    """Every drawn participant has two wells; the known bad corner is rejected."""
    cfg = Config()
    params = sample_subject_parameters(2000, cfg, np.random.default_rng(7))
    check(
        "every sampled participant is bistable",
        all(is_bistable(p) for p in params),
        f"{sum(not is_bistable(p) for p in params)} of {len(params)} monostable",
    )

    # A draw from the nominal ranges that is not bistable: 27 d^2 = 2.02 > 4 c^3 = 1.84.
    monostable = SubjectParams(a=1.0, c=0.772, d=0.274, b=1.0, sigma=0.14)
    check(
        "the known monostable corner is rejected",
        not is_bistable(monostable),
        "predicate accepted a single-well parameter set",
    )

    features = landscape_features(
        cfg.x_grid, true_potential(cfg.x_grid, monostable)
    )
    check(
        "the rejected corner really has one well",
        features.minima_x.size == 1,
        f"found {features.minima_x.size} minima",
    )
    check("a one-well landscape has no fabricated saddle",
          not features.is_bistable and np.isnan(features.saddle_x))


def test_divergences_handle_empty_bins() -> None:
    """JS is finite without smoothing; 0 log 0 = 0 must be implemented, not hoped for."""
    a = np.array([1.0, 0.0])
    b = np.array([0.0, 1.0])
    check("JS of disjoint point masses is log 2",
          abs(js_divergence(a, b) - np.log(2)) < 1e-15, f"got {js_divergence(a, b)}")
    check("JS of identical sparse distributions is zero", js_divergence(a, a) == 0.0)
    p = np.array([0.5, 0.0, 0.5, 0.0])
    q = np.array([0.25, 0.0, 0.75, 0.0])
    expected = js_divergence(p[[0, 2]], q[[0, 2]])
    check("bins empty in both distributions contribute nothing",
          abs(js_divergence(p, q) - expected) < 1e-15)
    check("KL with q missing p's support is infinite", kl_divergence(a, b) == np.inf)
    check("KL of identical sparse distributions is zero", kl_divergence(a, a) == 0.0)
    for bad, label in ((np.array([1.0, -0.1]), "negative mass"),
                       (np.array([0.0, 0.0]), "no mass"),
                       (np.array([np.nan, 1.0]), "non-finite")):
        try:
            js_divergence(bad, a)
            raised = False
        except ValueError:
            raised = True
        check(f"JS rejects {label}", raised)
    # Without empty bins the masked sum must equal the plain expression exactly,
    # so the zero-mass handling changes nothing when no bin is empty.
    rng = np.random.default_rng(5)
    p, q = rng.random(80) + 1e-8, rng.random(80) + 1e-8
    p, q = p / p.sum(), q / q.sum()
    m = 0.5 * (p + q)
    plain = float(0.5 * np.sum(p * np.log(p / m)) + 0.5 * np.sum(q * np.log(q / m)))
    check("JS without empty bins is bit-identical to the plain formula",
          js_divergence(p, q) == plain)


def test_target_modes() -> None:
    """Oracle targets are the drift; finite differences are noisy increments."""
    try:
        Config(target_mode="finiteDiference")
        raised = False
    except ValueError:
        raised = True
    check("a misspelt target mode is rejected", raised)
    check("target mode is case-insensitive",
          not Config(target_mode="FiniteDifference").uses_oracle_drift)

    p = SubjectParams(a=1.0, c=1.0, d=0.1, b=1.0, sigma=0.14)
    cfg_fd = Config(target_mode="finiteDifference")
    u = np.zeros(300)
    x = simulate_subject(p, u, cfg_fd, -1.0, np.random.default_rng(3))
    oracle = drift_targets(x, u, p, CFG)
    increments = drift_targets(x, u, p, cfg_fd)
    check("oracle targets equal the analytical drift",
          np.array_equal(oracle, true_drift(x[:-1], u[:-1], p)))
    check("finite-difference targets are increments over dt",
          np.allclose(increments, np.diff(x) / cfg_fd.dt))
    noise_sd = np.std(increments - oracle)
    check("finite-difference targets carry process noise of size sigma/sqrt(dt)",
          abs(noise_sd - p.sigma / np.sqrt(cfg_fd.dt)) < 0.15, f"sd {noise_sd:.3f}")

    from perturbsim.robustness import _calibration_data
    pool_oracle = _calibration_data(p, replace(CFG, test_steps=200), 1)
    pool_fd = _calibration_data(p, replace(cfg_fd, test_steps=200), 1)
    check("robustness calibration pools share states across target modes",
          np.array_equal(pool_oracle[0], pool_fd[0]) and np.array_equal(pool_oracle[1], pool_fd[1]))
    check("robustness calibration honours finite-difference targets",
          not np.allclose(pool_oracle[2], pool_fd[2]))
    # Rebuild episode 1 from its keyed stream: its last target must be the
    # increment to episode 1's own final state, not to episode 2's first state.
    from perturbsim.dynamics import make_calibration_input
    cfg_small = replace(cfg_fd, test_steps=200)
    rng = keyed_rng(cfg_small.seed, "calibration_episodes", 1)
    u1 = make_calibration_input(cfg_small.test_steps, cfg_small, rng)
    x1 = simulate_subject(p, u1, cfg_small, -1.0, rng)
    last = cfg_small.test_steps - 2
    check("finite differences never straddle two calibration episodes",
          pool_fd[2][last] == (x1[-1] - x1[-2]) / cfg_small.dt
          and pool_fd[0].size == 2 * (cfg_small.test_steps - 1))

    pop_fd = generate_population_dataset_regime(
        [p], 200, replace(cfg_fd, burn_in=10), "perturbational", np.random.default_rng(1))
    pop_or = generate_population_dataset_regime(
        [p], 200, replace(CFG, burn_in=10), "perturbational", np.random.default_rng(1))
    check("population pretraining honours finite-difference targets",
          np.array_equal(pop_fd.x, pop_or.x) and not np.allclose(pop_fd.y, pop_or.y))


def test_keyed_seeds() -> None:
    check("keyed seeds are reproducible", keyed_seed(11, "calibration_indices", 3, 5, 0)
          == keyed_seed(11, "calibration_indices", 3, 5, 0))
    distinct = {keyed_seed(11, "calibration_indices", 3, n, 0) for n in (2, 3, 5, 8, 20)}
    check("calibration sizes get distinct streams", len(distinct) == 5)
    check("run seed is part of the key",
          keyed_seed(11, "training", "passive") != keyed_seed(23, "training", "passive"))
    check("purpose is part of the key",
          keyed_seed(11, "training", "passive") != keyed_seed(11, "training", "perturbational"))
    a = keyed_rng(7, "x").standard_normal(4)
    b = keyed_rng(7, "x").standard_normal(4)
    check("keyed generators replay the same stream", np.array_equal(a, b))
    try:
        keyed_seed(-1, "x")
        raised = False
    except ValueError:
        raised = True
    check("negative key parts are rejected", raised)


def test_boundary_diagnostics() -> None:
    x = np.array([0.0, 2.3, -2.3, 1.0])
    check("boundary fraction counts states on the clip", boundary_fraction(x, 2.3) == 0.5)
    p = SubjectParams(a=1.0, c=1.0, d=0.0, b=1.0, sigma=0.14)
    cfg = replace(CFG, test_steps=600, test_pulse_start=100)
    x0 = initial_state_from_params(p)
    curve = transition_probability_curve(true_drift_fn(p), cfg, x0, 0.0, p.sigma, 6, 9)
    curve2, max_abs, frac = transition_probability_curve(
        true_drift_fn(p), cfg, x0, 0.0, p.sigma, 6, 9, return_diagnostics=True)
    check("dose diagnostics leave the curve unchanged", np.array_equal(curve, curve2))
    check("true system stays inside the clip on the dose grid",
          max_abs < cfg.state_clip and frac == 0.0, f"max |x| {max_abs:.3f}")
    unstable = lambda xs, us: 5.0 * np.asarray(xs) + 0.0 * np.asarray(us)
    _, max_abs, frac = transition_probability_curve(
        unstable, cfg, x0, 0.0, p.sigma, 6, 9, return_diagnostics=True)
    check("a non-confining drift is flagged at the clip",
          max_abs == cfg.state_clip and frac > 0.5, f"fraction {frac:.2f}")


def test_regression_config_compatibility() -> None:
    """Field-wise config check: new options pass only at their defaults."""
    from check_regression import config_defaults, config_problems
    defaults = config_defaults()
    archived = dict(defaults)
    archived.pop("example_calibration_index")  # pretend this field is new
    same = dict(defaults)
    problems, accepted = config_problems(archived, same, defaults)
    check("a new setting at its default passes the regression config check",
          problems == [] and accepted == ["example_calibration_index"])
    moved = dict(defaults, example_calibration_index=defaults["example_calibration_index"] + 1)
    problems, _ = config_problems(archived, moved, defaults)
    check("a new setting away from its default fails", len(problems) == 1)
    changed = dict(defaults, seed=defaults["seed"] + 1)
    problems, _ = config_problems(archived, changed, defaults)
    check("a changed archived setting fails", any("'seed'" in m for m in problems))
    missing = dict(defaults)
    missing.pop("seed")
    problems, _ = config_problems(archived, missing, defaults)
    check("a removed archived setting fails", any("missing" in m for m in problems))
    unknown = dict(defaults, not_a_field=1)
    problems, _ = config_problems(archived, unknown, defaults)
    check("an undeclared setting fails", any("not a declared" in m for m in problems))


def test_robustness_boundary_diagnostics_per_ensemble() -> None:
    """Clipping under the 3.00 pulse must not be attributed to the 2.25 pulse."""
    from perturbsim.robustness import DIAGNOSTICS, ENSEMBLES, _score_model
    p = SubjectParams(a=1.0, c=1.0, d=0.0, b=1.0, sigma=0.14)
    cfg = replace(CFG, test_steps=400, test_pulse_start=100,
                  distribution_replicates=6, response_eval_stride=50)

    def breaks_above_2_6(x, u):
        x, u = np.asarray(x), np.asarray(u)
        return true_drift(x, u, p) + 60.0 * np.maximum(u - 2.6, 0.0)

    scores = _score_model(breaks_above_2_6, p, cfg, 1, 3.0)
    check("robustness rows carry one diagnostic set per ensemble",
          all(key in scores for key in DIAGNOSTICS) and len(ENSEMBLES) == 4)
    inside = [scores[f"maxAbsState{e}"] for e in ENSEMBLES if e.endswith("Interpolation")]
    outside = [scores[f"maxAbsState{e}"] for e in ENSEMBLES if e.endswith("Extrapolation")]
    check("clipping under the out-of-support pulse is attributed to it",
          all(v == cfg.state_clip for v in outside) and all(v < cfg.state_clip for v in inside),
          f"2.25: {max(inside):.2f}, 3.00: {min(outside):.2f}")
    check("boundary fractions follow the same split",
          all(scores[f"boundaryFraction{e}"] > 0 for e in ENSEMBLES if e.endswith("Extrapolation"))
          and all(scores[f"boundaryFraction{e}"] == 0 for e in ENSEMBLES if e.endswith("Interpolation")))
    check("the paired true ensembles stay inside the clip",
          all(scores[f"trueMaxAbsState{e}"] < cfg.state_clip for e in ENSEMBLES))


def test_scratch_mlp() -> None:
    """Scratch MLP: identity scaling, own dataset, keyed init, fits its calibration set."""
    from perturbsim.model import (IDENTITY_SCALE, fit_scratch_mlp, physical_dataset,
                                  scratch_mlp_drift_fn)
    p = SubjectParams(a=1.0, c=1.0, d=0.1, b=1.0, sigma=0.14)
    rng = np.random.default_rng(0)
    x = rng.uniform(-1.5, 1.5, 12)
    u = rng.uniform(-1.5, 1.5, 12)
    y = true_drift(x, u, p)
    cal = physical_dataset(x, u, y)
    check("scratch MLP data are in physical coordinates",
          np.array_equal(cal.xs, x) and np.array_equal(cal.ys, y))
    scaled = standardise(Dataset(x=x.copy(), u=u.copy(), y=y.copy(),
                                 subject=np.zeros(12, dtype=int)),
                         Scale(0.1, 1.2, 0.0, 1.1, 0.0, 2.0))
    try:
        fit_scratch_mlp(NetConfig(), scaled, OptConfig(), keyed_rng(1, "t"), epochs=5)
        raised = False
    except ValueError:
        raised = True
    check("scratch MLP refuses a population-scaled dataset", raised)
    model, e, history = fit_scratch_mlp(NetConfig(), cal, OptConfig(), keyed_rng(1, "t"),
                                        epochs=3000, loss_every=100)
    drift = scratch_mlp_drift_fn(model, e)
    rmse = float(np.sqrt(np.mean((drift(x, u) - y) ** 2)))
    check("scratch MLP fits its calibration set", rmse < 0.05 * np.std(y),
          f"RMSE {rmse:.4f} vs SD {np.std(y):.3f}")
    check("scratch MLP loss history decreases", history[-1] < 0.01 * history[0])
    from perturbsim.model import _shared_loss_and_gradients
    returned = _shared_loss_and_gradients(model, cal.xs, cal.us, cal.ys,
                                          np.zeros(12, dtype=int), OptConfig())[0]
    check("scratch MLP returns its lowest-loss iterate",
          returned <= history.min() + 1e-15, f"{returned:.3g} vs history min {history.min():.3g}")
    other, _, _ = fit_scratch_mlp(NetConfig(), cal, OptConfig(), keyed_rng(2, "t"), epochs=1)
    same, _, _ = fit_scratch_mlp(NetConfig(), cal, OptConfig(), keyed_rng(1, "t"), epochs=1)
    first, _, _ = fit_scratch_mlp(NetConfig(), cal, OptConfig(), keyed_rng(1, "t"), epochs=1)
    check("scratch MLP initialisation follows its key",
          np.array_equal(same.W1, first.W1) and not np.array_equal(other.W1, first.W1))
    check("identity scale is the identity", IDENTITY_SCALE == Scale(0.0, 1.0, 0.0, 1.0, 0.0, 1.0))


def test_pilot_terminal_spike() -> None:
    """A spike at the last checkpoint: raw criterion not reached, best-so-far defined."""
    from pilot_scratch_mlp import assess
    t_max = 100
    history = np.concatenate([np.geomspace(1.0, 1e-3, 9), [1e-3, 0.5]])  # 11 checkpoints
    out = assess(history, t_max)
    check("terminal spike reports the raw criterion as not reached",
          out["T99raw"] is None and out["plateauedRaw"] is False)
    check("terminal spike leaves the best-so-far criterion defined",
          out["T99"] is not None and out["T99"] <= t_max and out["plateaued"])
    out = assess(np.geomspace(1.0, 1e-3, 11), t_max)
    check("without spikes both criteria agree", out["T99raw"] == out["T99"])


def test_frozen_design() -> None:
    """Fixed design choices; changing them must be deliberate."""
    from run_robustness import ANALYSIS_SEEDS, DEFAULT_SEEDS, RESERVED_SEEDS
    check("scratch MLP budget is fixed at 5,500 epochs", OptConfig().scratch_mlp_epochs == 5500)
    check("analysis seeds are the fixed 20",
          ANALYSIS_SEEDS == (11, 23, 37, 51, 71, *range(101, 116))
          and DEFAULT_SEEDS == ANALYSIS_SEEDS and len(set(ANALYSIS_SEEDS)) == 20)
    check("pilot seed is not an analysis seed", not set(RESERVED_SEEDS) & set(ANALYSIS_SEEDS))
    import inspect
    from perturbsim import model as model_module
    source = inspect.getsource(model_module.fit_scratch_mlp)
    check("scratch MLP keeps its lowest-loss iterate", "best_params" in source)


def test_distribution_summaries() -> None:
    from perturbsim.evaluate import summarise_results
    from perturbsim.robustness import METRICS, summarise_rows
    values = np.full((4, 1, 3), np.nan)
    values[:, 0, 0] = [1.0, 2.0, 3.0, 10.0]
    results = {name: values.copy() for name in __import__("perturbsim").METRIC_NAMES}
    summary = summarise_results(results, replace(CFG, calibration_sizes=(2,)))
    s = summary["flowRMSE"]
    check("primary summary gives median and quartiles",
          s["median"][0, 0] == 2.5 and s["q1"][0, 0] == 1.75 and s["q3"][0, 0] == 4.75
          and s["n"][0, 0] == 4)
    check("all-NaN cells give NaN quartiles and a zero count",
          np.isnan(s["median"][0, 1]) and s["n"][0, 1] == 0)
    rows = [{"condition": "c", "trainingSeed": 1, "calibrationSize": 2, "model": "m",
             **{m: v for m in METRICS}} for v in (1.0, 2.0, 3.0, 10.0)]
    item = summarise_rows(rows)[0]
    check("run-level summary gives median and quartiles",
          item["flowRMSEMedian"] == 2.5 and item["flowRMSEQ1"] == 1.75
          and item["flowRMSEQ3"] == 4.75)


def test_figure_condition_filter() -> None:
    """Figure S1 must not average oracle and finite-difference runs."""
    from make_robustness_figures import select_condition
    rows = [{"condition": c, "trainingSeed": str(seed), "calibrationSize": "2",
             "model": "m", "flowRMSEMean": "1"}
            for c in ("core", "finite_difference_targets") for seed in (1, 2, 3)]
    selected, n = select_condition(rows, "core", ("m",), expect_runs=3)
    check("figure rows are restricted to one condition",
          n == 3 and all(r["condition"] == "core" for r in selected))
    other_cell = [dict(r, model="m2") for r in rows if r["condition"] == "core"]
    two_cells = rows + other_cell
    swapped = [dict(r) for r in two_cells]
    swapped[0]["trainingSeed"] = "999"  # same count in that cell, different run
    for broken, label in ((rows[:2] + rows[3:], "a missing run"),
                          (rows + [rows[0]], "a duplicated run")):
        try:
            select_condition(broken, "core", ("m",), expect_runs=3)
            raised = False
        except SystemExit:
            raised = True
        check(f"figure condition check rejects {label}", raised)
    for args, label in (((swapped, ("m", "m2"), 3, None),
                         "a swapped run across cells, by count"),
                        ((swapped, ("m", "m2"), None, None),
                         "a swapped run across cells, by run set"),
                        (([dict(r) if i else dict(r, trainingSeed="999")
                           for i, r in enumerate(rows)], ("m",), 3, {1, 2, 3}),
                         "a swapped run in a single cell, by seed list")):
        broken, models, n, seeds = args
        try:
            select_condition(broken, "core", models, expect_runs=n, expect_seeds=seeds)
            raised = False
        except SystemExit:
            raised = True
        check(f"figure condition check rejects {label}", raised)
    select_condition(two_cells, "core", ("m", "m2"), expect_runs=3, expect_seeds={1, 2, 3})
    check("figure condition check accepts the exact expected seeds", True)
    # Without an expected count, cells must still share one run set.
    mixed = rows + [dict(r, trainingSeed="999") if i == 0 else r
                    for i, r in enumerate(other_cell)]
    try:
        select_condition(mixed, "core", ("m", "m2"))
        raised = False
    except SystemExit:
        raised = True
    check("figure condition check rejects cells with different run sets", raised)


def test_calibration_sampling() -> None:
    """Stratified sampling is unchanged; uniform sampling follows the pool."""
    from perturbsim.evaluate import sample_calibration_indices
    from perturbsim.storage import config_mismatches
    u = np.concatenate([np.full(480, 1.0), np.zeros(520)])  # 48% perturbed
    for n, k in ((2, 1), (3, 2), (5, 2), (8, 4)):
        idx = sample_calibration_indices(u, n, 0.5, 7)
        check(f"stratified sampling keeps round(n/2) perturbed samples at n = {n}",
              idx.size == n and int(np.sum(np.abs(u[idx]) > 0.15)) == k)
    idx = sample_calibration_indices(u, 5, 0.5, 7, "uniform")
    check("uniform sampling returns n distinct sorted indices",
          idx.size == 5 and np.unique(idx).size == 5 and np.all(np.diff(idx) > 0))
    check("uniform sampling is reproducible",
          np.array_equal(idx, sample_calibration_indices(u, 5, 0.5, 7, "uniform")))
    none_perturbed = np.mean([
        not np.any(np.abs(u[sample_calibration_indices(u, 2, 0.5, s, "uniform")]) > 0.15)
        for s in range(4000)])
    expected = (520 / 1000) * (519 / 999)
    check("uniform sampling misses the perturbed stratum at the pool's rate (n = 2)",
          abs(none_perturbed - expected) < 0.03, f"{none_perturbed:.3f} vs {expected:.3f}")
    try:
        Config(cal_sampling="random")
        raised = False
    except ValueError:
        raised = True
    check("an unknown calibration sampling method is rejected", raised)
    cached = {k: v for k, v in __import__("json").loads(
        __import__("json").dumps(__import__("dataclasses").asdict(CFG))).items()
        if k != "cal_sampling"}
    check("a cache without cal_sampling loads for the default design",
          config_mismatches(cached, CFG) == [])
    check("a cache without cal_sampling is refused for uniform sampling",
          len(config_mismatches(cached, replace(CFG, cal_sampling="uniform"))) == 1)


def test_mean_trajectory_metric() -> None:
    """Ensemble-mean trajectory RMSE: zero for the true drift, finite unsmoothed JS."""
    from perturbsim.metrics import empirical_probability, mean_response_js_divergence
    p = SubjectParams(a=1.0, c=1.0, d=0.1, b=1.0, sigma=0.14)
    cfg = replace(CFG, test_steps=300)
    x0 = initial_state_from_params(p)
    seed = keyed_seed(11, "mean_trajectory_ensemble", 1)
    truth = simulate_ensemble(true_drift_fn(p), np.zeros(300), cfg, x0, 40, p.sigma, seed)
    again = simulate_ensemble(true_drift_fn(p), np.zeros(300), cfg, x0, 40, p.sigma, seed)
    check("a perfect model scores zero ensemble-mean trajectory RMSE",
          np.sqrt(np.mean((again.mean(axis=1) - truth.mean(axis=1)) ** 2)) == 0.0)
    shifted = lambda x, u: true_drift(x, u, p) + 0.3
    model = simulate_ensemble(shifted, np.zeros(300), cfg, x0, 40, p.sigma, seed)
    check("a biased drift scores a positive ensemble-mean trajectory RMSE",
          np.sqrt(np.mean((model.mean(axis=1) - truth.mean(axis=1)) ** 2)) > 0.01)
    raw = mean_response_js_divergence(truth, model, cfg.density_edges, 20, 0.0)
    smooth = mean_response_js_divergence(truth, model, cfg.density_edges, 20, 1e-8)
    check("unsmoothed response JS is finite and at most log 2",
          np.isfinite(raw) and 0 <= raw <= np.log(2) + 1e-12, f"{raw:.4f}")
    check("the pseudocount changes response JS only slightly here",
          abs(raw - smooth) < 1e-3, f"|diff| {abs(raw - smooth):.2e}")
    probs = empirical_probability(truth, cfg.density_edges, 0.0)
    check("unsmoothed histograms keep empty bins at zero", np.any(probs == 0))


def test_passive_calibration_pool() -> None:
    """Passive pool: zero input, same process innovations as the driven pool."""
    from perturbsim.dynamics import calibration_episode_input
    from perturbsim.robustness import _calibration_data
    from perturbsim.evaluate import sample_calibration_indices
    cfg_p = replace(CFG, cal_input="passive", test_steps=300)
    cfg_d = replace(CFG, test_steps=300)
    r1, r2 = np.random.default_rng(4), np.random.default_rng(4)
    u_d = calibration_episode_input(300, cfg_d, r1)
    u_p = calibration_episode_input(300, cfg_p, r2)
    check("passive calibration input is exactly zero", np.all(u_p == 0) and np.any(u_d != 0))
    check("passive and driven inputs advance the generator identically",
          r1.standard_normal() == r2.standard_normal())
    p = SubjectParams(a=1.0, c=1.0, d=0.1, b=1.0, sigma=0.14)
    xd, ud, _ = _calibration_data(p, cfg_d, 1)
    xp, up, _ = _calibration_data(p, cfg_p, 1)
    check("passive and driven pools share the initial-state jitter", xd[0] == xp[0])
    check("passive pool has no input and different trajectories",
          np.all(up == 0) and not np.array_equal(xd, xp))
    idx = sample_calibration_indices(up, 5, 0.5, 3)
    check("stratified sampling from a passive pool returns n samples", idx.size == 5)
    try:
        Config(cal_input="resting")
        raised = False
    except ValueError:
        raised = True
    check("an unknown calibration input mode is rejected", raised)


def main() -> int:
    for test in (
        test_potential_matches_drift,
        test_cumulative_trapezoid,
        test_landscape_features,
        test_sampled_population_is_bistable,
        test_matched_attractor_error,
        test_divergences,
        test_percentile_convention,
        test_shared_gradients,
        test_embedding_adaptation_recovers_a_known_subject,
        test_full_adaptation_updates_a_copy,
        test_cubic_baseline_recovers_the_true_coefficients,
        test_identification_control_datasets,
        test_rollout_matches_euler_maruyama_without_noise,
        test_strong_pulse_causes_a_transition,
        test_divergences_handle_empty_bins,
        test_target_modes,
        test_keyed_seeds,
        test_boundary_diagnostics,
        test_regression_config_compatibility,
        test_robustness_boundary_diagnostics_per_ensemble,
        test_scratch_mlp,
        test_pilot_terminal_spike,
        test_frozen_design,
        test_distribution_summaries,
        test_figure_condition_filter,
        test_calibration_sampling,
        test_mean_trajectory_metric,
        test_passive_calibration_pool,
    ):
        test()

    print()
    if FAILURES:
        print(f"{len(FAILURES)} check(s) failed: {', '.join(FAILURES)}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
