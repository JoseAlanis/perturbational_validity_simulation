#!/usr/bin/env python3
"""Run repeated-seed controls and sensitivity analyses, with checkpointing.

Work is split into blocks, one per (condition, seed). Each finished block is
appended to the subject-level CSV and recorded, with its full configuration, in
``completed_blocks.jsonl``. Rerunning with the same output directory skips the
recorded blocks and runs the rest. Before anything runs, the existing CSV is
validated: every (condition, seed, system, size, model) key must be unique,
every recorded block must have exactly its expected keys, and no rows may
exist for an unrecorded block. A failure stops the run rather than appending
to a damaged file. A recorded block whose configuration differs from the
requested one also stops the run; use a fresh output directory for a changed
design.

BLAS is pinned to one thread per process so results do not depend on the
number of workers; parallelism comes from ``--workers`` running blocks side by
side.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import csv
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from perturbsim import Config, NetConfig, OptConfig
from perturbsim.robustness import (
    CALIBRATION_COLUMNS,
    DIAGNOSTICS,
    METRICS,
    RobustnessCondition,
    expected_models,
    run_condition,
    summarise_rows,
    write_rows,
)

DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "results" / "robustness"
#: Seeds of the twenty repeated runs.
#: Consecutive seeds are fine because every stream is hashed through
#: SeedSequence with its purpose; 1001 is reserved for the MLP pilot.
ANALYSIS_SEEDS = (11, 23, 37, 51, 71, *range(101, 116))
DEFAULT_SEEDS = ANALYSIS_SEEDS
SUBJECT_FILE = "robustness_subject_level.csv"
SUMMARY_FILE = "robustness_by_training_run.csv"
BLOCKS_FILE = "completed_blocks.jsonl"
KEY_COLUMNS = ("condition", "trainingSeed", "subject", "calibrationSize", "model")
#: Seeds used to fix design choices; analysis runs must not reuse them.
RESERVED_SEEDS = {1001: "scratch MLP convergence pilot (pilot_scratch_mlp.py)"}
INT_COLUMNS = ("trainingSeed", "subject", "calibrationSize")


def sensitivity_conditions(seed: int, quick: bool) -> list[RobustnessCondition]:
    """Return one-factor-at-a-time sensitivity conditions."""
    cfg = Config(
        seed=seed,
        test_subjects=3 if quick else 10,
        train_steps_per_subject=300 if quick else 1000,
        test_steps=300 if quick else 1000,
        invariant_steps=400 if quick else 2500,
        invariant_burn_in=80 if quick else 500,
        distribution_replicates=6 if quick else 20,
        response_eval_stride=50,
        calibration_sizes=(5,),
        example_calibration_index=0,
        test_pulse_start=90 if quick else 300,
    )
    net = NetConfig()
    opt = OptConfig(
        pretrain_epochs=4 if quick else 40,
        adaptation_epochs=12 if quick else 80,
    )
    if quick:
        opt = replace(opt, scratch_mlp_epochs=200)
    specs = [
        ("baseline", cfg, net),
        ("training_population_20", replace(cfg, train_subjects=20), net),
        ("training_population_100", replace(cfg, train_subjects=100), net),
        ("diffusion_0.10", replace(cfg, sigma_range=(0.10, 0.10)), net),
        ("diffusion_0.20", replace(cfg, sigma_range=(0.20, 0.20)), net),
        ("hidden_width_12", cfg, replace(net, hidden1=12, hidden2=12)),
        ("hidden_width_48", cfg, replace(net, hidden1=48, hidden2=48)),
        ("embedding_dim_1", cfg, replace(net, embedding_dim=1)),
        ("embedding_dim_6", cfg, replace(net, embedding_dim=6)),
        ("calibration_perturbed_0.25", replace(cfg, cal_perturbed_fraction=0.25), net),
        ("calibration_perturbed_0.75", replace(cfg, cal_perturbed_fraction=0.75), net),
        (
            "pretraining_amplitude_1.20",
            replace(cfg, train_pulse_amplitude_range=(-1.20, 1.20)),
            net,
        ),
        (
            "pretraining_amplitude_3.00",
            replace(cfg, train_pulse_amplitude_range=(-3.00, 3.00)),
            net,
        ),
        (
            "pretraining_probability_0.015",
            replace(cfg, train_pulse_probability=0.015),
            net,
        ),
        (
            "pretraining_probability_0.070",
            replace(cfg, train_pulse_probability=0.070),
            net,
        ),
    ]
    return [RobustnessCondition(name, condition_cfg, condition_net, opt)
            for name, condition_cfg, condition_net in specs]


def core_condition(seed: int, quick: bool) -> RobustnessCondition:
    """Return the repeated-seed control condition."""
    cfg = Config(seed=seed)
    opt = OptConfig()
    if quick:
        cfg = replace(
            cfg, train_subjects=6, test_subjects=3,
            train_steps_per_subject=300, test_steps=300,
            invariant_steps=400, invariant_burn_in=80,
            distribution_replicates=6, response_eval_stride=50,
            test_pulse_start=90,
        )
        opt = replace(opt, pretrain_epochs=4, adaptation_epochs=12,
                      scratch_mlp_epochs=200)
    return RobustnessCondition("core", cfg, NetConfig(), opt)


def finite_difference_condition(seed: int, quick: bool) -> RobustnessCondition:
    """Core condition with finite-difference targets for pretraining and calibration.

    Keyed streams make it a matched pair with the core condition at the same
    seed: same populations, trajectories, participants, calibration pools and
    evaluation innovations; only the supervision targets differ.
    """
    core = core_condition(seed, quick)
    cfg = replace(core.cfg, target_mode="finiteDifference")
    return RobustnessCondition("finite_difference_targets", cfg, core.net, core.opt)


SAMPLING_SIZES = (2, 3, 5, 8, 20)


def calibration_pool_conditions(seed: int, quick: bool) -> list[RobustnessCondition]:
    """Matched driven and idealised passive calibration.

    Both use the core design without ablations and share every keyed stream,
    including the process innovations of the calibration episodes; the passive
    pool has exactly zero input. The driven condition reproduces the core runs
    and carries the pool-coverage columns for the comparison.
    """
    core = core_condition(seed, quick)
    return [
        RobustnessCondition("driven_calibration", core.cfg, core.net, core.opt),
        RobustnessCondition("passive_calibration", replace(core.cfg, cal_input="passive"),
                            core.net, core.opt),
    ]


def sampling_conditions(seed: int, quick: bool) -> list[RobustnessCondition]:
    """Matched stratified and uniform calibration sampling.

    Both use the core design without ablations at sizes 2, 3, 5, 8 and 20 and
    share every keyed stream, so they differ only in how the calibration
    subset is drawn from the same pool.
    """
    core = core_condition(seed, quick)
    return [
        RobustnessCondition("stratified_sampling", core.cfg, core.net, core.opt),
        RobustnessCondition("uniform_sampling", replace(core.cfg, cal_sampling="uniform"),
                            core.net, core.opt),
    ]


@dataclass(frozen=True)
class Block:
    """One (condition, seed) unit of work."""

    condition: RobustnessCondition
    calibration_sizes: tuple[int, ...]
    include_ablations: bool

    @property
    def key(self) -> tuple[str, int]:
        return (self.condition.name, self.condition.cfg.seed)

    def expected_keys(self) -> set[tuple]:
        name, seed = self.key
        return {
            (name, seed, subject, size, model)
            for subject in range(1, self.condition.cfg.test_subjects + 1)
            for size in self.calibration_sizes
            for model in expected_models(self.include_ablations)
        }

    def description(self) -> dict:
        record = {
            "condition": self.condition.name,
            "seed": self.condition.cfg.seed,
            "calibrationSizes": list(self.calibration_sizes),
            "includeAblations": self.include_ablations,
            "models": list(expected_models(self.include_ablations)),
            "rowSchema": [*CALIBRATION_COLUMNS, *METRICS, *DIAGNOSTICS],
            "cfg": asdict(self.condition.cfg),
            "net": asdict(self.condition.net),
            "opt": asdict(self.condition.opt),
        }
        text = json.dumps(record, sort_keys=True)
        record["configHash"] = hashlib.sha256(text.encode()).hexdigest()[:16]
        return record


def requested_blocks(args: argparse.Namespace) -> list[Block]:
    reserved = sorted(set(args.seeds) & set(RESERVED_SEEDS))
    if reserved:
        raise SystemExit(
            "seed(s) reserved for design pilots, not for analysis: "
            + ", ".join(f"{s} ({RESERVED_SEEDS[s]})" for s in reserved)
        )
    blocks = []
    core_sizes = (2, 5) if args.quick else (2, 5, 20)
    for seed in args.seeds:
        if args.analysis in ("core", "all"):
            blocks.append(Block(core_condition(seed, args.quick), core_sizes, True))
        if args.analysis in ("sensitivity", "all"):
            blocks.extend(
                Block(condition, (5,), False)
                for condition in sensitivity_conditions(seed, args.quick)
            )
        if args.analysis == "calibration_pool":
            sizes = (2, 5) if args.quick else (2, 5, 20)
            blocks.extend(Block(condition, sizes, False)
                          for condition in calibration_pool_conditions(seed, args.quick))
        if args.analysis == "sampling":
            sizes = (2, 5) if args.quick else SAMPLING_SIZES
            blocks.extend(Block(condition, sizes, False)
                          for condition in sampling_conditions(seed, args.quick))
        if args.analysis == "finite_difference":
            blocks.append(
                Block(finite_difference_condition(seed, args.quick), core_sizes, False)
            )
    return blocks


def _normalise(row: dict) -> dict:
    """Give a CSV row the types run_condition produces."""
    out = dict(row)
    for column in INT_COLUMNS:
        out[column] = int(out[column])
    for column in (*METRICS, *DIAGNOSTICS, *CALIBRATION_COLUMNS, "extrapolationAmplitude"):
        if column in out and out[column] != "":
            out[column] = float(out[column])
    return out


def _row_key(row: dict) -> tuple:
    return tuple(row[column] for column in KEY_COLUMNS)


def load_checkpoint(output_dir: Path) -> tuple[list[dict], dict[tuple, dict]]:
    """Read and validate earlier results; return rows and recorded blocks."""
    subject_path = output_dir / SUBJECT_FILE
    blocks_path = output_dir / BLOCKS_FILE

    recorded: dict[tuple, dict] = {}
    if blocks_path.exists():
        for line in blocks_path.read_text().splitlines():
            if line.strip():
                record = json.loads(line)
                key = (record["condition"], record["seed"])
                if key in recorded:
                    raise SystemExit(f"{blocks_path}: block {key} recorded twice")
                recorded[key] = record

    rows: list[dict] = []
    if subject_path.exists():
        with subject_path.open(newline="") as handle:
            rows = [_normalise(row) for row in csv.DictReader(handle)]
    if rows and not blocks_path.exists():
        raise SystemExit(
            f"{subject_path} has rows but no {BLOCKS_FILE}; it predates "
            "checkpointing. Use a fresh --output-dir."
        )

    seen: dict[tuple, int] = {}
    for row in rows:
        seen[_row_key(row)] = seen.get(_row_key(row), 0) + 1
    duplicates = [key for key, count in seen.items() if count > 1]
    if duplicates:
        raise SystemExit(
            f"{subject_path}: {len(duplicates)} duplicate row keys, "
            f"e.g. {duplicates[0]}"
        )

    by_block: dict[tuple, set] = {}
    for key in seen:
        by_block.setdefault(key[:2], set()).add(key)
    for block_key, keys in by_block.items():
        if block_key not in recorded:
            raise SystemExit(
                f"{subject_path}: rows for unrecorded block {block_key} "
                "(an interrupted write?). Remove them or use a fresh --output-dir."
            )
    for block_key, record in recorded.items():
        name, seed = block_key
        expected = {
            (name, seed, subject, size, model)
            for subject in range(1, record["cfg"]["test_subjects"] + 1)
            for size in record["calibrationSizes"]
            for model in record["models"]
        }
        found = by_block.get(block_key, set())
        if found != expected:
            missing, extra = len(expected - found), len(found - expected)
            raise SystemExit(
                f"{subject_path}: block {block_key} is incomplete or altered "
                f"({missing} expected keys missing, {extra} unexpected). "
                "Use a fresh --output-dir."
            )
    return rows, recorded


def append_block(output_dir: Path, block: Block, rows: list[dict]) -> None:
    """Append one finished block: rows first, then the record that vouches for them."""
    found = {_row_key(row) for row in rows}
    if len(found) != len(rows) or found != block.expected_keys():
        raise RuntimeError(f"block {block.key} produced an unexpected set of rows")

    subject_path = output_dir / SUBJECT_FILE
    new_file = not subject_path.exists()
    with subject_path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        if new_file:
            writer.writeheader()
        else:
            with subject_path.open(newline="") as existing:
                header = next(csv.reader(existing))
            if header != list(rows[0]):
                raise RuntimeError(f"{subject_path}: column layout changed")
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())
    with (output_dir / BLOCKS_FILE).open("a") as handle:
        handle.write(json.dumps(block.description(), sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _run_block(block: Block) -> tuple[Block, list[dict], float]:
    started = time.time()
    rows = run_condition(
        block.condition, block.calibration_sizes,
        include_ablations=block.include_ablations, verbose=False,
    )
    return block, rows, time.time() - started


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--analysis",
        choices=("core", "sensitivity", "finite_difference", "sampling",
                 "calibration_pool", "all"),
        default="all",
        help="'all' runs core and sensitivity; finite_difference is run on request",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument(
        "--workers", type=int, default=1,
        help="blocks run in parallel; results do not depend on this number",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    _, recorded = load_checkpoint(output_dir)
    pending = []
    for block in requested_blocks(args):
        record = recorded.get(block.key)
        if record is None:
            pending.append(block)
        elif record["configHash"] != block.description()["configHash"]:
            raise SystemExit(
                f"block {block.key} is recorded with a different configuration; "
                "use a fresh --output-dir"
            )
        else:
            print(f"skipping recorded block {block.key}", flush=True)

    print(f"{len(pending)} block(s) to run", flush=True)
    if args.workers > 1 and len(pending) > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(_run_block, block) for block in pending]
            for future in as_completed(futures):
                block, rows, seconds = future.result()
                append_block(output_dir, block, rows)
                print(f"finished block {block.key} in {seconds:.0f} s", flush=True)
    else:
        for block in pending:
            block, rows, seconds = _run_block(block)
            append_block(output_dir, block, rows)
            print(f"finished block {block.key} in {seconds:.0f} s", flush=True)

    rows, _ = load_checkpoint(output_dir)
    if rows:
        summary_path = write_rows(summarise_rows(rows), output_dir / SUMMARY_FILE)
        print(f"Wrote {output_dir / SUBJECT_FILE}")
        print(f"Wrote {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
