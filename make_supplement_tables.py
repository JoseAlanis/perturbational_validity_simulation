#!/usr/bin/env python3
"""Write the repeated-run supplementary tables as LaTeX from the result files.

Every number is read from the 20-run outputs and rounded once, so the
supplement can be regenerated rather than retyped:

* ``table_ablation_rows.tex``: body rows of the identification-ablation table.
* ``table_boundary_runs.tex``: repeated-run state-boundary counts, oracle and
  finite-difference targets.
* ``table_contrasts_<condition>.tex``: paired contrasts of perturbational
  pretraining against each comparator, one table per target mode, for the
  calibration-held-out pulse (the out-of-support pulse stays in the CSV).

With ``--primary NPZ`` it also writes, from the primary run:

* ``table_boundary_primary.tex``: mean errors after excluding the systems whose
  from-scratch fit reached the state boundary (one exclusion mask per size,
  all models), with the counts stated in the caption.
* ``boundary_primary_objects.csv``: per simulated object, how many from-scratch
  fits reached the boundary and the mean fraction of its states lying on it.
* ``table_fig4_values.tex``: the values behind Figure 4, median with
  quartiles and the mean over the 20 held-out systems.

    uv run python make_supplement_tables.py [RUNS_DIR] [--primary NPZ]
"""

from __future__ import annotations

import csv
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parent
DEFAULT_RUNS = ROOT / "results" / "runs20"
CLIP = 2.3
SIZES = (2, 5, 20)

METRIC_LABELS = {
    "flowRMSE": ("Controlled-flow RMSE", 2),
    "landscapeRMSE": ("Landscape RMSE", 2),
    "responseJSInterpolation": ("Response divergence (2.25)", 3),
    "responseJSExtrapolation": ("Response divergence (3.00)", 3),
    "transitionProbabilityErrorInterpolation": ("Transition-probability error (2.25)", 3),
    "transitionProbabilityErrorExtrapolation": ("Transition-probability error (3.00)", 3),
}
# The contrast tables print the calibration-held-out pulse only. The contrasts for
# the out-of-support pulse stay in paired_contrasts.csv.
CONTRAST_METRICS = tuple(k for k in METRIC_LABELS if not k.endswith("Extrapolation"))
COMPARATORS = {
    "passive_frozen": "Passive, embedding only",
    "passive_full": "Passive, full adaptation",
    "scratch": "Cubic from scratch",
    "scratch_mlp": "MLP from scratch",
}
BOUNDARY_MODELS = {
    "scratch": "Cubic from scratch",
    "scratch_mlp": "MLP from scratch",
    "passive_frozen": "Passive, embedding only",
    "passive_full": "Passive, full adaptation",
    "state_coverage": "State coverage only",
    "input_excitation": "Input excitation only",
    "perturbational": "Perturbational",
}
CONDITIONS = {"core": "Oracle targets", "finite_difference_targets": "Finite-difference targets"}


def read(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def num(value: float, digits: int) -> str:
    text = f"{value:.{digits}f}"
    return "0." + "0" * digits if text in (f"-0.{'0' * digits}",) else text


def ablation_rows(runs: list[dict], contrasts: dict) -> str:
    def stats(model, n, metric):
        values = [float(r[f"{metric}Mean"]) for r in runs
                  if r["condition"] == "core" and r["model"] == model
                  and r["calibrationSize"] == str(n)]
        assert len(values) == 20, (model, n, metric, len(values))
        return statistics.mean(values), statistics.stdev(values)

    lines = []
    for i, metric in enumerate(("flowRMSE", "landscapeRMSE", "responseJSInterpolation",
                                "transitionProbabilityErrorInterpolation")):
        label = {"transitionProbabilityErrorInterpolation": "Transition-prob. error (2.25)"}.get(
            metric, METRIC_LABELS[metric][0])
        if i:
            lines.append("\\addlinespace")
        lines.append(f"\\multicolumn{{6}}{{@{{}}l}}{{\\emph{{{label}}}}} \\\\")
        for n in SIZES:
            cells = [f"${m:.2f} \\pm {s:.2f}$" for m, s in
                     (stats(model, n, metric) for model in
                      ("state_coverage", "input_excitation", "perturbational"))]
            k = contrasts[("core", metric, str(n), "input_excitation", "state_coverage")]
            ratio = f"{float(k['ratio']):.2f} ({float(k['ratioLow']):.2f}--{float(k['ratioHigh']):.2f})"
            lines.append(f"{n} & " + " & ".join(cells) + f" & {k['favoursFocal']} & {ratio} \\\\")
    return "\n".join(lines) + "\n"


def boundary_table(subjects: list[dict]) -> str:
    def hit(row, pulse):
        return any(float(row[f"maxAbsState{kind}{pulse}"]) >= CLIP for kind in ("Response", "Transition"))

    body = []
    true_max = 0.0
    for c, (condition, title) in enumerate(CONDITIONS.items()):
        if c:
            body.append("\\addlinespace")
        body.append(f"\\multicolumn{{4}}{{@{{}}l}}{{\\emph{{{title}}}}} \\\\")
        for model, label in BOUNDARY_MODELS.items():
            cells = []
            for n in SIZES:
                sel = [r for r in subjects if r["condition"] == condition
                       and r["model"] == model and r["calibrationSize"] == str(n)]
                if not sel:
                    break
                assert len(sel) == 400, (condition, model, n, len(sel))
                cells.append(f"{sum(hit(r, 'Interpolation') for r in sel)} / "
                             f"{sum(hit(r, 'Extrapolation') for r in sel)}")
                true_max = max(true_max, *(float(r[f"trueMaxAbsState{k}{p}"]) for r in sel
                                          for k in ("Response", "Transition")
                                          for p in ("Interpolation", "Extrapolation")))
            if cells:
                body.append(f"{label} & " + " & ".join(cells) + " \\\\")
    return (r"""\begin{table*}[!t]
\caption{\textbf{State-boundary diagnostic for the repeated runs.}
Number of the 400 fits per cell (20 runs of 20 held-out systems) in which a
model reached the imposed state boundary $|x|=2.3$ in either of the two
ensembles simulated under a pulse, for the calibration-held-out pulse of
amplitude 2.25 and the out-of-support pulse of amplitude 3.00
(2.25 / 3.00). The two ensembles of a pulse use different innovations, so these per-pulse counts are unions, and per-ensemble counts accompany the code output.
The true system never reached the boundary (largest state """ + f"{true_max:.2f}" + r""").
Ablation models were run with oracle targets only.}
\label{tab:supp-boundary-runs}
\centering
\small
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lccc}
\toprule
\textbf{Model} & \textbf{$n_{\mathrm{cal}}=2$} & \textbf{$n_{\mathrm{cal}}=5$} & \textbf{$n_{\mathrm{cal}}=20$} \\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular*}
\end{table*}
""")


def contrast_table(contrasts: dict, condition: str, label: str, caption_mode: str) -> str:
    body = []
    for i, metric in enumerate(CONTRAST_METRICS):
        name, digits = METRIC_LABELS[metric]
        if i:
            body.append("\\addlinespace")
        body.append(f"\\multicolumn{{4}}{{@{{}}l}}{{\\emph{{{name}}}}} \\\\")
        for comparator, comp_label in COMPARATORS.items():
            cells = []
            for n in SIZES:
                k = contrasts[(condition, metric, str(n), "perturbational", comparator)]
                assert int(k["nUnits"]) == 20
                cells.append(f"${num(float(k['meanDiff']), digits)}$ "
                             f"[${num(float(k['tLow']), digits)}$, ${num(float(k['tHigh']), digits)}$]")
            body.append(f"{comp_label} & " + " & ".join(cells) + " \\\\")
    return (r"""\begin{table*}[!t]
\caption{\textbf{Paired contrasts of perturbational pretraining across twenty runs, """ + caption_mode + r""".}
Entries are the mean over runs of the run-level paired difference,
perturbational minus comparator, with a 95\% $t$ interval over the twenty runs
in brackets. Negative values favour perturbational pretraining. Each
run-level difference is first averaged over the 20 held-out systems of the run,
which share calibration samples and evaluation innovations across models.
Run counts, ratio intervals and the contrasts for the out-of-support pulse of
amplitude 3.00 accompany the code output. Values in parentheses after metric
names are pulse amplitudes.}
\label{""" + label + r"""}
\centering
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lccc}
\toprule
\textbf{Comparator} & \textbf{$n_{\mathrm{cal}}=2$} & \textbf{$n_{\mathrm{cal}}=5$} & \textbf{$n_{\mathrm{cal}}=20$} \\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular*}
\end{table*}
""")


PRIMARY_LABELS = {
    "meanTrajectoryRMSE": "Ensemble-mean trajectory RMSE",
    "flowRMSE": "Controlled-flow RMSE",
    "invariantJS": "Occupancy JS divergence",
    "responseJS": "Response JS divergence",
    "transitionProbabilityRMSECommonSaddle": "Dose-transition RMSE",
    "attractorError": "Attractor-location error",
}
OBJECT_COLUMNS = (
    ("boundaryFractionRollouts", "Rollouts"),
    ("boundaryFractionMeanTrajectory", "Mean traj."),
    ("boundaryFractionOccupancy", "Occupancy"),
    ("boundaryFractionResponse", "Response"),
    ("boundaryFractionDose", "Dose grid"),
)


def _count_phrase(sizes, counts):
    """'12, 10 and 2 ... at two, three and five' from the sizes with a nonzero count."""
    words = {2: "two", 3: "three", 5: "five", 8: "eight", 12: "twelve", 20: "20",
             35: "35", 60: "60", 100: "100"}
    hit = [(n, c) for n, c in zip(sizes, counts) if c]
    join = lambda items: items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]
    later = [n for n in sizes if n > hit[-1][0]]
    # the sentence says "in none from <size> onwards", so the zeros must be contiguous
    assert later and [n for n, _ in hit] == sizes[:len(hit)], "boundary counts are not a leading block"
    return (join([str(c) for _, c in hit]), join([words[n] for n, _ in hit]), words[later[0]])


def boundary_primary_objects(npz_path: Path) -> list[dict]:
    """Per simulated object, how many from-scratch fits reached the boundary and how
    much of the object lay on it. Written as CSV. The table gives the totals in its
    caption."""
    import numpy as np
    with np.load(npz_path) as d:
        sizes = [int(n) for n in d["calibrationSizes"]]
        frac = {k: d[f"results__{k}"] for k, _ in OBJECT_COLUMNS}
    rows = []
    for ci, n in enumerate(sizes):
        for key, name in OBJECT_COLUMNS:
            f = frac[key][:, ci, 0]
            hit = f > 0
            rows.append({"nCal": n, "object": name, "systemsOnBoundary": int(hit.sum()),
                         "meanFractionOnBoundary": f"{np.mean(f[hit]):.4f}" if hit.any() else ""})
    return rows


def boundary_primary_table(npz_path: Path) -> str:
    import numpy as np
    with np.load(npz_path) as d:
        sizes = [int(n) for n in d["calibrationSizes"]]
        reached = d["results__maxAbsState"] >= CLIP
        values = {k: d[f"results__{k}"] for k in PRIMARY_LABELS}

    counts = [[int(reached[:, ci, m].sum()) for ci in range(len(sizes))] for m in range(3)]
    # the caption states that neither pretrained model reached the boundary
    assert not any(counts[1]) and not any(counts[2]), "a pretrained model reached the boundary"
    n_systems = reached.shape[0]
    how_many, at_sizes, none_from = _count_phrase(sizes, counts[0])
    shown = [n for n, c in zip(sizes, counts[0]) if c]

    rows, first = [], True
    for metric, label in PRIMARY_LABELS.items():
        if not first:
            rows.append("\\addlinespace")
        first = False
        for j, n in enumerate(shown):
            ci = sizes.index(n)
            keep = ~reached[:, ci, 0]
            v = values[metric][:, ci, :]
            cells = " & ".join(f"{np.nanmean(v[keep, m]):.3f}" for m in range(3))
            rows.append(f"{label if j == 0 else ''} & {n} ({int(keep.sum())}) & {cells} \\\\")
    return (r"""\begin{table*}[!t]
\caption{\textbf{State-boundary sensitivity for the primary run.}
Every simulation clips the state at $|x|\leq2.3$. The true system and the two
pretrained models never reached this boundary. The from-scratch cubic model
reached it in """ + how_many + " of the " + str(n_systems) + r""" held-out systems at """ + at_sizes + r"""
calibration evaluations, and in none from """ + none_from + r""" onwards. Entries are mean errors
after excluding those systems for all three models, with the number of systems
kept in parentheses after the calibration size. Full-sample means are in
Table~\ref{tab:supp-fig4-values}. Because the subset is selected by a property
of one model's fit, the table shows whether the ranking persists among the
remaining systems, not that the boundary convention leaves the full-sample
values unaffected. Table~\ref{tab:supp-boundary-runs} gives the repeated runs.}
\label{tab:supp-boundary}
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabularx}{\textwidth}{L{1.00}cccc}
\toprule
\textbf{Metric} & \textbf{$n_{\mathrm{cal}}$ (kept)} & \textbf{From scratch} & \textbf{Passive} & \textbf{Perturbational} \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabularx}
\end{table*}
""")


def fig4_values_table(npz_path: Path) -> str:
    import numpy as np
    from perturbsim import Config
    from perturbsim.evaluate import summarise_results
    with np.load(npz_path) as d:
        sizes = [int(n) for n in d["calibrationSizes"]]
        results = {k[len("results__"):]: d[k] for k in d.files if k.startswith("results__")}
    cfg = Config(calibration_sizes=tuple(sizes))
    summary = summarise_results(results, cfg)

    def fmt(v):
        if v == 0:
            return "0"
        return f"{v:.3f}" if v >= 0.0005 else "$<$0.001"

    rows, first = [], True
    for metric, label in PRIMARY_LABELS.items():
        if not first:
            rows.append("\\addlinespace")
        first = False
        rows.append(f"\\multicolumn{{7}}{{@{{}}l}}{{\\emph{{{label}}}}} \\\\")
        for n in (2, 3, 5, 8, 20, 100):
            ci = sizes.index(n)
            cells = []
            for m in range(3):
                item = summary[metric]
                count = int(item["n"][ci, m])
                note = "" if count == 20 else f"$^{{{count}}}$"
                median, q1, q3 = (fmt(item[k][ci, m]) for k in ("median", "q1", "q3"))
                # one entry when median and both quartiles print the same
                spread = median if median == q1 == q3 else f"{median} [{q1}, {q3}]"
                cells.append(spread + note)
                cells.append(fmt(item["mean"][ci, m]))
            rows.append(f"{n} & " + " & ".join(cells) + " \\\\")
    return (r"""\begin{table*}[!t]
\caption{\textbf{Values behind Fig.~4.}
Median [first quartile, third quartile] and mean over the 20 held-out systems
of the primary run at selected calibration sizes. Fig.~4 shows the medians and quartiles. A superscript gives the number of systems when a metric was
undefined for some. Values below 0.001 are shown as $<$0.001 and exact zeros as 0, and a single entry is given when the median and both quartiles print alike.
The full grid of sizes is in the accompanying code output.}
\label{tab:supp-fig4-values}
\centering
\footnotesize
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}ccccccc}
\toprule
 & \multicolumn{2}{c}{\textbf{From scratch}} & \multicolumn{2}{c}{\textbf{Passive pretraining}} & \multicolumn{2}{c}{\textbf{Perturbational pretraining}} \\
\textbf{$n_{\mathrm{cal}}$} & Median [quartiles] & Mean & Median [quartiles] & Mean & Median [quartiles] & Mean \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular*}
\end{table*}
""")


def main(argv=None) -> int:
    argv = list(argv or [])
    primary = None
    if "--primary" in argv:
        i = argv.index("--primary")
        primary = Path(argv[i + 1])
        del argv[i:i + 2]
    runs_dir = Path(argv[0]) if argv else DEFAULT_RUNS
    out = runs_dir / "tables"
    out.mkdir(parents=True, exist_ok=True)
    runs = read(runs_dir / "robustness_by_training_run.csv")
    subjects = read(runs_dir / "robustness_subject_level.csv")
    contrasts = {}
    for sub in ("contrasts_core", "contrasts_fd"):
        for r in read(runs_dir / sub / "paired_contrasts.csv"):
            if r["block"] == "runs":
                contrasts[(r["condition"], r["metric"], r["nCal"], r["focal"], r["comparator"])] = r
    (out / "table_ablation_rows.tex").write_text(ablation_rows(runs, contrasts))
    (out / "table_boundary_runs.tex").write_text(boundary_table(subjects))
    (out / "table_contrasts_core.tex").write_text(
        contrast_table(contrasts, "core", "tab:supp-contrasts-oracle", "oracle targets"))
    (out / "table_contrasts_finite_difference.tex").write_text(
        contrast_table(contrasts, "finite_difference_targets", "tab:supp-contrasts-fd",
                       "finite-difference targets"))
    if primary is not None:
        (out / "table_boundary_primary.tex").write_text(boundary_primary_table(primary))
        objects = boundary_primary_objects(primary)
        with (out / "boundary_primary_objects.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(objects[0]))
            writer.writeheader()
            writer.writerows(objects)
        (out / "table_fig4_values.tex").write_text(fig4_values_table(primary))
    print(f"Wrote tables to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
