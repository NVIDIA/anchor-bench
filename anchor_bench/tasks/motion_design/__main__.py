# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Select informative SO101 calibration recordings from Anchor-Lab."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel

from anchor_bench.core.artifacts import (
    config_hash,
    resolve_repo_root,
    write_yaml,
)
from anchor_bench.data.datasets import download_huggingface_dataset
from anchor_bench.schema.dataset import HuggingFaceDatasetSource
from anchor_bench.schema.trajectory import TrajectoryConfig
from anchor_bench.tasks.trajectory.generator import generate_positions

from .fisher import (
    DEFAULT_FISHER,
    DT_NS,
    JOINTS,
    Design,
    Excitation,
    diagnostics,
    load_design,
    position_information,
)
from .fisher import weakest as score_design

PREFIX = "so101-sysid-50motion-"
REVISION = "be6010113e7b769e68f2779fbdf321908725f929"


def read_recording(path):
    fields = [f"{joint}/actual_q" for joint in JOINTS] + [
        f"{joint}/command_q" for joint in (*JOINTS, "jaw")
    ]
    frame = pd.read_parquet(
        path,
        columns=["time_ns", "experiment", "field", "value"],
        filters=[("field", "in", fields)],
    )
    if (
        frame.experiment.isna().any()
        or frame.experiment.astype(str).str.strip().eq("").any()
        or frame.experiment.nunique() != 1
        or set(frame.field) != set(fields)
    ):
        raise ValueError(
            f"{path}: expected one complete experiment for actual_q and command_q"
        )
    if (
        frame.time_ns.isna().any()
        or not pd.api.types.is_integer_dtype(frame.time_ns)
        or frame.duplicated(["time_ns", "field"]).any()
        or not np.isfinite(frame.value).all()
    ):
        raise ValueError(f"{path}: invalid timestamps or non-finite values")
    commands = frame.loc[frame.field.str.endswith("/command_q")]
    jaw = commands.loc[commands.field == "jaw/command_q", "time_ns"]
    missing = commands.loc[~commands.time_ns.isin(jaw), "time_ns"]
    if not missing.empty:
        raise ValueError(
            f"{path}: missing jaw/command_q at {missing.nunique()} arm command timestamps "
            f"(first time_ns={missing.min()})"
        )
    return frame.sort_values("time_ns")


def information(path, design, *, stats=None):
    frame = read_recording(path)
    series = [
        frame[frame.field == f"{joint}/{field}"]
        for field in ("actual_q", "command_q")
        for joint in JOINTS
    ]
    start = max(s.time_ns.iloc[0] for s in series)
    stop = min(s.time_ns.iloc[-1] for s in series)
    grid = (
        int(start)
        + np.arange((int(stop) - int(start)) // DT_NS + 1, dtype=np.int64) * DT_NS
    )
    valid = np.ones(len(grid), dtype=bool)
    positions = []
    for s in series:
        t = s.time_ns.to_numpy()
        if len(t) < 2:
            raise ValueError(f"{path}: insufficient position samples")
        upper = np.searchsorted(t, grid).clip(1, len(t) - 1)
        # Only interpolated points depend on the length of the preceding gap.
        valid &= (grid == t[upper]) | (t[upper] - t[upper - 1] <= 100_000_000)
        positions.append(np.interp(grid - start, t - start, s.value))
    q = np.array(positions).T
    indices = np.flatnonzero(valid)
    total = np.zeros((len(JOINTS), 5, 5))
    count = 0
    for segment in np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1):
        if len(segment) < 11:
            continue
        actual, command = np.split(q[segment], 2, axis=1)
        total += position_information(actual, command, design, stats=stats)
        count += len(segment) - 10
    if not count:
        raise ValueError(f"{path}: no continuous eleven-sample interval")
    return total


def select(scores, target=1.0):
    remaining = sorted(p for p in scores if p.name.startswith(PREFIX + "train-"))
    selected = []
    total = (
        np.zeros_like(scores[remaining[0]])
        if remaining
        else np.zeros((len(JOINTS), 5, 5))
    )
    while remaining:
        best = max(
            remaining,
            key=lambda p: np.linalg.slogdet(np.eye(5) + total + scores[p])[1].sum(),
        )
        total += scores[best]
        selected.append(best)
        remaining.remove(best)
        if score_design(total) >= target:
            break
    return selected, total


def load_pack(pack):
    """Validate axis order, timing and units before scoring any commands."""
    config = TrajectoryConfig.model_validate(yaml.safe_load(pack.read_text()))
    axes = [a.name.lower() for a in config.actuators]
    if config.sample_rate_hz != 50 or axes != [*JOINTS, "jaw"]:
        raise ValueError("The proposal pack must use the SO101 axes at 50 Hz")
    if [a.unit for a in config.actuators] != ["rad"] * len(JOINTS) + ["normalized"]:
        raise ValueError(
            "SO101 motion pack requires rad for all arm axes and normalized for jaw"
        )
    return config


def additions(initial, candidates, design, limit=3):
    """Greedy conditional information gain, with one identity prior per joint."""
    total = initial.copy()
    remaining = dict(sorted(candidates.items()))
    result = []
    params = list(design.fisher.tolerances.model_dump())

    def objective(blocks):
        return float(np.linalg.slogdet(blocks)[1].sum())

    while remaining and len(result) < limit:
        prior = np.eye(5) + total
        name = max(remaining, key=lambda key: objective(prior + remaining[key]))
        blocks = remaining.pop(name)
        gain = objective(prior + blocks) - objective(prior)
        if gain <= 1e-10:
            break
        before = np.linalg.inv(prior).diagonal(axis1=1, axis2=2)
        after = np.linalg.inv(prior + blocks).diagonal(axis1=1, axis2=2)
        reductions = 100 * (1 - np.sqrt(after / before))
        j, k = np.unravel_index(reductions.argmax(), reductions.shape)
        previous = score_design(total)
        total += blocks
        result.append(
            {
                "name": name,
                "logdet_gain": gain,
                "before": previous,
                "after": score_design(total),
                "strongest_joint": JOINTS[j],
                "strongest_parameter": params[k],
                "reduction_percent": float(reductions[j, k]),
                "regularized_error_reduction_percent": reductions.tolist(),
            }
        )
    return result


def propose(total, pack, design, recorded=()):
    """Rank additional command traces against the measured baseline."""
    config = load_pack(pack)
    commands = {}
    candidates = {}
    known = {
        Path(name).stem.removeprefix(PREFIX + "train-").replace("-", "_")
        for name in recorded
    }
    for trajectory in config.trajectories:
        if trajectory.name.replace("-", "_") in known:
            continue
        q = generate_positions(config, trajectory)
        if len(q) < 11:
            continue
        arm = q[:, : len(JOINTS)]
        commands[trajectory.name] = q
        candidates[trajectory.name] = position_information(arm, arm, design)
    return additions(total, candidates, design), commands


def choose_baseline(files, design, names=None, *, pinned=False):
    training = sorted(p.name for p in files if p.name.startswith(PREFIX + "train-"))
    baseline = names if names is not None else design.baseline if pinned else training
    if len(set(baseline)) != len(baseline) or set(baseline) - set(training):
        raise ValueError("Baseline requires distinct, available training filenames")
    return design.model_copy(update={"baseline": list(baseline)})


def run(
    files,
    output,
    pack=Path("examples/trajectory/so101_motion_pack.yaml"),
    *,
    design=None,
    report_hash=None,
    source=None,
):
    design = design or choose_baseline(files, load_design())
    target = design.fisher.target
    stats = {path: Excitation() for path in files}
    scores = {
        path: information(path, design, stats=record) for path, record in stats.items()
    }
    selected, total = select(scores, target)
    weakest = score_design(total)
    by_name = {p.name: p for p in scores}
    choose_baseline(files, design, design.baseline)
    baseline = (
        None
        if not design.baseline
        else np.sum([scores[by_name[n]] for n in design.baseline], axis=0)
    )

    initial = baseline if baseline is not None else np.zeros_like(total)
    available = {
        path.name: blocks
        for path, blocks in scores.items()
        if path.name.startswith(PREFIX + "train-") and path.name not in design.baseline
    }
    recommendations = additions(initial, available, design)
    generated, commands_by_name = propose(initial, pack, design, by_name)

    def duration_metrics(paths, blocks):
        seconds = sum(stats[p].samples for p in paths) * DT_NS / 1e9
        return {
            "valid_seconds": seconds,
            "min_eigenvalue_per_second": score_design(blocks) / seconds
            if seconds
            else None,
        }

    report = {
        **duration_metrics(selected, total),
        "recording_duration": {
            p.name: duration_metrics([p], m) for p, m in scores.items()
        },
        "selected": [p.name for p in selected],
        "recorded_additions": recommendations,
        "generated_additions": generated,
        "adequate": weakest >= target,
        "design": design.model_dump(),
        "parameter_order": list(design.fisher.tolerances.model_dump()),
        "joint_diagnostics": diagnostics(
            total, target=target, recordings=[stats[p] for p in selected]
        ),
        "baseline": {
            **duration_metrics([by_name[n] for n in design.baseline], baseline),
            "adequate": score_design(initial) >= target,
            "min_eigenvalue": None if baseline is None else score_design(baseline),
            "joint_diagnostics": {}
            if baseline is None
            else diagnostics(
                baseline,
                target=target,
                recordings=[stats[by_name[n]] for n in design.baseline],
            ),
        },
        "joint_order": JOINTS,
        "min_eigenvalue": weakest,
        "recording_diagnostics": {
            p.name: diagnostics(m, target=target, recordings=[stats[p]])
            for p, m in scores.items()
        },
        "individual_min_eigenvalue": {
            p.name: score_design(m) for p, m in scores.items()
        },
    }
    output.mkdir(parents=True, exist_ok=True)

    def export(path, recordings, generated_names):
        with path.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["recording", "time_ns", "field", "value"])
            for name in recordings:
                frame = read_recording(by_name[name])
                commands = frame.loc[frame.field.str.endswith("/command_q")]
                writer.writerows(
                    (name, t, f, v)
                    for t, f, v in commands[["time_ns", "field", "value"]].itertuples(
                        index=False, name=None
                    )
                )
            for name in generated_names:
                for i, row in enumerate(commands_by_name[name]):
                    writer.writerows(
                        (name, i * DT_NS, joint + "/command_q", value)
                        for joint, value in zip((*JOINTS, "jaw"), row)
                    )

    export(output / "profiles.csv", report["selected"], [])
    export(
        output / "additional_profiles.csv",
        [item["name"] for item in recommendations],
        [item["name"] for item in generated],
    )
    proposal_path = output / "proposed_motion.csv"
    if generated and not report["baseline"]["adequate"]:
        first = generated[0]
        report["proposal"] = {
            "name": first["name"],
            "predicted_min_eigenvalue": first["after"],
            "commands": proposal_path.name,
        }
    else:
        proposal_path.unlink(missing_ok=True)
    if "proposal" in report:
        export(proposal_path, [], [report["proposal"]["name"]])
    (output / "fisher.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    if report_hash is not None:
        from .report import write_report

        write_report(report_hash, output, scores, report, pack, source, PREFIX, design)
    return report


class MotionDesignConfig(BaseModel):
    """Inputs that identify a profiler run independently of the output root."""

    task: str = "so101_motion_design"
    source: HuggingFaceDatasetSource | Path | None
    local_files_sha256: dict[str, str]
    proposal_pack: Path
    proposal_pack_sha256: str
    design: Design
    sample_interval_ns: int
    run_label: str | None


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def publish_run(stage: Path, destination: Path) -> None:
    """Publish a completed run and roll back replaced files on a write failure."""
    if not destination.exists():
        stage.rename(destination)
        return
    # Keep unrelated results such as cmaes_pilot and any user files intact.
    outputs = destination / "motion_profiler"
    outputs.mkdir(exist_ok=True)
    backup = stage.parent / "previous"
    backup.mkdir()
    targets = [outputs / p.name for p in (stage / "motion_profiler").iterdir()]
    proposal = outputs / "proposed_motion.csv"
    if proposal not in targets:
        targets.append(proposal)
    targets.append(destination / "config.yaml")
    replaced = []
    try:
        for target in targets:
            src = stage / target.relative_to(destination)
            if target.exists():
                if not target.is_file():
                    raise ValueError(f"Expected an output file at {target}")
                target.rename(backup / target.name)
            replaced.append(target)
            if src.exists():
                src.rename(target)
    except BaseException:
        for target in reversed(replaced):
            saved = backup / target.name
            if saved.exists():
                saved.replace(target)
            else:
                target.unlink(missing_ok=True)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument(
        "--cold-start",
        action="store_true",
        help="Plan from zero recordings without downloading data",
    )
    parser.add_argument(
        "--proposal-pack",
        type=Path,
        default=Path("examples/trajectory/so101_motion_pack.yaml"),
    )
    inputs.add_argument(
        "--data-dir",
        type=Path,
        help="Local directory of SO101 Parquet recordings (skip Hugging Face)",
    )
    parser.add_argument(
        "--baseline",
        nargs="+",
        help="Exact training filenames already collected. Defaults to all local training files or the five reference motions on the Hub.",
    )
    destinations = parser.add_mutually_exclusive_group()
    destinations.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Parent of the configuration hash directory",
    )
    destinations.add_argument(
        "--output",
        type=Path,
        help="Run directory containing config.yaml and motion_profiler/, bypassing the generated hash",
    )
    parser.add_argument(
        "--fisher-config",
        type=Path,
        default=DEFAULT_FISHER,
        help="YAML design tolerances, noise and target",
    )
    parser.add_argument(
        "--run-label", help="Optional label included in the configuration hash"
    )
    args = parser.parse_args()
    load_pack(args.proposal_pack)
    source = None
    if args.cold_start:
        files = []
    elif args.data_dir is None:
        source = HuggingFaceDatasetSource(
            provider="huggingface",
            repo_id="nvidia/Anchor-Lab",
            revision=REVISION,
            paths=[f"data/so101_arm_50motion/{PREFIX}*.parquet"],
        )
        files = [f.path for f in download_huggingface_dataset(source)]
    else:
        if not args.data_dir.is_dir():
            parser.error("--data-dir must be an existing directory")
        files = sorted(args.data_dir.glob(PREFIX + "*.parquet"))
        if not files and any(args.data_dir.iterdir()):
            parser.error(
                f"No {PREFIX}*.parquet files in {args.data_dir}. Use --cold-start to plan without recordings."
            )
    config = MotionDesignConfig(
        source=source if source is not None else args.data_dir,
        local_files_sha256={p.name: _digest(p) for p in files} if args.data_dir else {},
        proposal_pack=args.proposal_pack,
        proposal_pack_sha256=_digest(args.proposal_pack),
        design=choose_baseline(
            files,
            load_design(args.fisher_config),
            args.baseline,
            pinned=source is not None,
        ),
        sample_interval_ns=DT_NS,
        run_label=args.run_label,
    )
    root = args.output_root or resolve_repo_root() / "outputs" / "actuator_sys_id"
    run_dir = (args.output or root / config_hash(config)).expanduser()
    config_path = run_dir / "config.yaml"
    if config_path.exists():
        saved = yaml.safe_load(config_path.read_text())
        if not isinstance(saved, dict) or saved.get("task") != config.task:
            parser.error("Output directory contains a different task configuration.")
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=run_dir.parent) as temp:
        stage = Path(temp) / "run"
        stage.mkdir()
        write_yaml(stage / "config.yaml", config.model_dump(mode="json"))
        report = run(
            files,
            stage / "motion_profiler",
            args.proposal_pack,
            design=config.design,
            report_hash=config_hash(config),
            source=source,
        )
        publish_run(stage, run_dir)
    output = run_dir / "motion_profiler"
    print(
        "Baseline:",
        report["design"]["baseline"],
        "adequate:",
        report["baseline"]["adequate"],
    )
    for key in ("recorded_additions", "generated_additions"):
        for item in report[key]:
            print(
                f"{key} {item['name']}   {item['strongest_joint']} {item['strongest_parameter']}   estimated error reduction {item['reduction_percent']:.2f}%"
            )
    if "proposal" in report:
        print(
            f"Suggested next motion: {report['proposal']['name']} ({output / 'proposed_motion.csv'})"
        )
    print(
        f"Standalone selection {report['selected']} (adequate={report['adequate']}). Results in {output}"
    )


if __name__ == "__main__":
    main()
