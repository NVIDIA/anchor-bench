# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from pypdf import PdfReader

from anchor_bench.tasks.motion_design.__main__ import (
    JOINTS,
    PREFIX,
    MotionDesignConfig,
    additions,
    choose_baseline,
    information,
    run,
    select,
)
from anchor_bench.tasks.motion_design.fisher import (
    Excitation,
    diagnostics,
    load_design,
    position_information,
    sensitivities,
    weakest,
)


def test_complementary_training_recordings():
    a, b, h = [
        Path(PREFIX + s + ".parquet") for s in ["train-a", "train-b", "heldout-h"]
    ]
    eye = np.eye(5)[None]
    selected, total = select({a: eye * 0.7, b: eye * 0.4, h: eye * 10})
    assert selected == [a, b]
    np.testing.assert_allclose(total, eye * 1.1)


def test_stationary_recording_exports_original_commands(tmp_path):
    path = tmp_path / (PREFIX + "train-hold.parquet")
    rows = [
        (i * 20_000_000, "hold", joint + "/" + field, value)
        for i in range(30)
        for joint in (*JOINTS, "jaw")
        for field, value in [("actual_q", 0.0), ("command_q", 0.2)]
    ]
    pd.DataFrame(
        rows, columns=pd.Index(["time_ns", "experiment", "field", "value"])
    ).to_parquet(path)
    report = run([path], tmp_path)
    assert report["design"]["baseline"] == [path.name]
    assert not report["recorded_additions"]
    assert not report["adequate"]
    assert report["individual_min_eigenvalue"][path.name] == 0
    assert report["recording_diagnostics"][path.name]["rotation"]["samples"] == 20
    out = pd.read_csv(tmp_path / "profiles.csv")
    assert len(out) == 180
    assert set(out.value) == {0.2}
    assert set(out.recording) == {path.name}


def test_cold_start_proposes_commands_without_claiming_measured_information(tmp_path):
    report = run([], tmp_path)
    assert report["selected"] == [] and not report["adequate"]
    assert report["min_eigenvalue"] == 0
    assert report["proposal"]["predicted_min_eigenvalue"] == 0
    commands = pd.read_csv(tmp_path / "proposed_motion.csv")
    assert set(commands.field) == {joint + "/command_q" for joint in (*JOINTS, "jaw")}
    assert np.all(commands.groupby("time_ns").size().to_numpy() == 6)
    assert pd.read_csv(tmp_path / "profiles.csv").empty
    extras = pd.read_csv(tmp_path / "additional_profiles.csv")
    assert extras.recording.unique().tolist() == [
        item["name"] for item in report["generated_additions"]
    ]
    assert len(report["generated_additions"]) == 3


def test_report_elbow_uncertainty_uses_full_inverse():
    from anchor_bench.tasks.motion_design.report import parameter_gains

    base = np.eye(5)
    base[0, 1] = base[1, 0] = 0.5
    extra = np.diag([3, 0, 0, 0, 0])
    scores = {"chirp": base[None], "extra": extra[None]}
    gains = parameter_gains(scores, ["chirp"], 0)
    assert set(gains) == {"extra"}
    # Coupling reduces uncertainty even for the second, unexcited parameter.
    np.testing.assert_allclose(gains["extra"], 100 * (1 - np.sqrt([0.2, 0.8, 1, 1, 1])))
    assert not parameter_gains(scores, None, 0)
    assert not parameter_gains(scores, ["extra"], 0)


def _check_contents(path, expected):
    reader = PdfReader(path)
    page = reader.pages[1]
    assert "Baseline and recommended motions" in page.extract_text()
    destinations = []
    for ref in page.annotations or []:
        link = ref.get_object()
        assert link["/Subtype"] == "/Link"
        number = reader.get_page_number(link["/Dest"][0].get_object())
        assert number is not None
        destinations.append(number + 1)
    assert destinations == expected


def test_report_cli_cold_start(tmp_path, monkeypatch):
    from anchor_bench.tasks.motion_design.__main__ import main

    monkeypatch.setattr(
        "anchor_bench.tasks.motion_design.__main__.resolve_repo_root", lambda: tmp_path
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "profiler",
            "--cold-start",
        ],
    )
    main()
    root = tmp_path / "outputs" / "actuator_sys_id"
    (directory,) = root.iterdir()

    config = MotionDesignConfig.model_validate(
        yaml.safe_load((directory / "config.yaml").read_text())
    )
    assert (
        directory.name
        == hashlib.sha256(config.model_dump_json().encode()).hexdigest()[:8]
    )
    assert {p.name for p in directory.iterdir()} == {"config.yaml", "motion_profiler"}
    artifacts = directory / "motion_profiler"
    assert (artifacts / "profiles.csv").exists()
    assert (artifacts / "fisher.json").exists()
    pdf = artifacts / f"so101_{directory.name}.pdf"
    assert pdf.read_bytes().startswith(b"%PDF-")
    _check_contents(pdf, [1, 3, 4, 5])
    assert (artifacts / "proposed_motion.csv").exists()
    main()
    assert list(root.iterdir()) == [directory]
    monkeypatch.setattr(
        "sys.argv",
        [
            "profiler",
            "--cold-start",
            "--run-label",
            "trial-2",
            "--output-root",
            str(root),
        ],
    )
    main()
    assert len(list(root.iterdir())) == 2


def test_report_with_chirp_and_heldout(tmp_path):
    t = np.arange(500) * 0.02
    paths = []
    for label in ["train-chirp-sweep", "heldout-test"]:
        path = tmp_path / (PREFIX + label + ".parquet")
        paths.append(path)
        rows = [
            (
                i * 20_000_000,
                label,
                joint + "/" + field,
                value if field == "actual_q" else value + 0.12 * np.sin(3 * t[i]),
            )
            for i, value in enumerate(np.sin(t * t))
            for joint in (*JOINTS, "jaw")
            for field in ("actual_q", "command_q")
        ]
        pd.DataFrame(
            rows, columns=pd.Index(["time_ns", "experiment", "field", "value"])
        ).to_parquet(path)
    original = run(paths, tmp_path)
    assert original["adequate"]
    assert original["valid_seconds"] == pytest.approx(490 / 50)
    assert original["min_eigenvalue_per_second"] == pytest.approx(
        original["min_eigenvalue"] / (490 / 50)
    )
    assert set(original["recording_diagnostics"]) == {p.name for p in paths}
    assert original["selected"] == [paths[0].name]
    for data in original["recording_diagnostics"].values():
        assert set(data) == set(JOINTS)
        assert all(j["samples"] == 490 for j in data.values())
    assert not list(tmp_path.glob("*.pdf"))
    assert run(paths, tmp_path, report_hash="0123abcd") == original
    assert not (tmp_path / "proposed_motion.csv").exists()
    pdf = next(tmp_path.glob("so101_*.pdf"))
    assert len(PdfReader(pdf).pages) == 14
    _check_contents(pdf, [1, *range(3, 15)])
    pages = PdfReader(pdf).pages
    assert "parameter uncertainty" in pages[2].extract_text()
    assert "Time (s)" in pages[3].extract_text()
    assert "(°)" in pages[3].extract_text()
    assert (
        "heldout-test"
        not in pd.read_csv(tmp_path / "additional_profiles.csv").recording.to_list()
    )


def test_local_cli_rejects_unmatched_files(tmp_path, monkeypatch):

    from anchor_bench.tasks.motion_design.__main__ import main

    (tmp_path / "custom.parquet").touch()
    monkeypatch.setattr("sys.argv", ["profiler", "--data-dir", str(tmp_path)])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2


def test_clipped_pd_jacobian_matches_finite_difference():
    design = load_design()
    error = np.array([0.01, 0.2, -0.05])
    speed = np.array([0.3, -0.5, 0.1])
    accel = np.array([0.2, -0.7, 0.8])

    def torque(params):
        kp, kd, dry, viscous, inertia = params
        return (
            np.clip(kp * error - kd * speed, -design.effort_limit, design.effort_limit)
            - dry * np.tanh(speed / design.fisher.friction_speed_rad_s)
            - viscous * speed
            - inertia * accel
        )

    params = np.array([design.stiffness, design.damping, 0.25, 0.75, 0.05])
    step = 1e-5
    jacobian = np.column_stack(
        [
            (torque(params + delta) - torque(params - delta)) / (2 * step)
            for delta in np.eye(5) * step
        ]
    )
    np.testing.assert_allclose(
        sensitivities(error, speed, accel, design), jacobian, atol=1e-9
    )


def test_unsaturated_damping_is_confounded():
    design = load_design()
    t = np.arange(500) * 0.02
    q = (0.05 * np.sin(t * t))[:, None]
    blocks = position_information(q, q + 0.001, design)
    np.testing.assert_allclose(blocks[0, :, 1], blocks[0, :, 3])
    diag = diagnostics(blocks)["rotation"]
    assert diag["kind"] == "sensitivity cosine"
    assert diag["matrix"][1][3] == pytest.approx(1)
    assert weakest(blocks) == 0


def test_single_window_and_mismatched_experiments(tmp_path):
    path = tmp_path / (PREFIX + "train-minimal.parquet")
    df = _command_recording(range(11))
    df.to_parquet(path)
    design = load_design()
    np.testing.assert_allclose(information(path, design)[:, 0, 0], 0.01)
    df.loc[df.field.str.endswith("/command_q"), "experiment"] = "B"
    df.to_parquet(path)
    with pytest.raises(ValueError, match="one complete experiment"):
        run([path], tmp_path)
    assert not (tmp_path / "profiles.csv").exists()


def test_yaml_scaling_and_target(tmp_path):
    design = load_design()
    settings = design.fisher.model_dump()
    settings.update(noise_nm=0.2, target=0.6)
    path = tmp_path / "custom.yaml"
    path.write_text(yaml.safe_dump(settings))
    custom = load_design(path)
    q = np.zeros((11, 5))
    np.testing.assert_allclose(
        position_information(q, q + 0.01, custom),
        position_information(q, q + 0.01, design) / 4,
    )
    a, b = [Path(PREFIX + "train-" + name + ".parquet") for name in "ab"]
    assert select(
        {a: np.eye(5)[None] * 0.7, b: np.eye(5)[None] * 0.4}, custom.fisher.target
    )[0] == [a]


def test_explicit_run_directory_preserves_sibling_outputs(tmp_path, monkeypatch):
    from anchor_bench.tasks.motion_design.__main__ import main

    pilot = tmp_path / "cmaes_pilot" / "results.csv"
    pilot.parent.mkdir()
    pilot.write_text("existing results")
    monkeypatch.setattr(
        "sys.argv", ["profiler", "--cold-start", "--output", str(tmp_path)]
    )
    main()
    assert (tmp_path / "config.yaml").is_file()
    assert (tmp_path / "motion_profiler" / "fisher.json").is_file()
    assert not (tmp_path / "fisher.json").exists()
    config = MotionDesignConfig.model_validate(
        yaml.safe_load((tmp_path / "config.yaml").read_text())
    )
    digest = hashlib.sha256(config.model_dump_json().encode()).hexdigest()[:8]
    assert (tmp_path / "motion_profiler" / f"so101_{digest}.pdf").is_file()
    assert pilot.read_text() == "existing results"


def test_damping_metrics_pool_samples_and_exclude_clipped_rows():
    design = load_design()
    stats = Excitation()
    speed = np.array([0.01, 0.1, 0.2, -0.04, 0.3])[:, None] * np.ones((1, 5))
    error = np.zeros_like(speed)
    error[0, :] = 0.02
    error[-1, 0] = 0.2
    acceleration = np.eye(5, k=-2)
    rows = sensitivities(error, speed, acceleration, design, stats=stats)
    expected = rows[:4, 0][:, [0, 1, 2, 4]] * [1, 0.15, 0.05, 0.05] / 0.1
    assert np.linalg.matrix_rank(expected) == 4
    np.testing.assert_allclose(stats.reduced[0], expected.T @ expected)
    assert stats.clipped.tolist() == [1, 0, 0, 0, 0]
    other = Excitation(samples=5)
    blocks = np.diag([0.25, 0.5, 1.0, 2.0, 4.0])[None]
    diag = diagnostics(blocks, target=1, recordings=[stats, other])["rotation"]
    assert diag["samples"] == 10 and diag["clipped_samples"] == 1
    assert diag["saturation_percent"] == 10
    assert diag["rank"] == 5 and diag["effective_rank"] == 3
    assert diag["combined_damping_score"] == pytest.approx(
        np.linalg.eigvalsh(expected.T @ expected).min()
    )
    assert diag["damping_correlation"] == 0
    singular = diagnostics(np.zeros_like(blocks))["rotation"]
    assert singular["damping_correlation"] is None
    assert singular["saturation_percent"] is None


def test_partial_score_warns_without_changing_selection_score():
    partial = np.diag([0.0, 2.0, 3.0, 4.0, 5.0])
    coupled = np.eye(5)
    coupled[1, 3] = coupled[3, 1] = 0.98
    data = diagnostics(np.stack([partial, coupled, np.eye(5), np.zeros((5, 5))]))
    assert data["rotation"]["identifiable_score"] == 2
    assert data["rotation"]["min_eigenvalue"] == 0
    assert data["rotation"]["coupling_warning"]
    assert data["pitch"]["rank"] == 5
    assert data["pitch"]["coupling_warning"]
    assert not data["elbow"]["coupling_warning"]
    assert data["wrist_pitch"]["identifiable_score"] is None


@pytest.mark.parametrize(("axis", "unit"), [(0, "deg"), (5, "rad")])
def test_invalid_pack_units_rejected_before_outputs(tmp_path, monkeypatch, axis, unit):
    from anchor_bench.tasks.motion_design.__main__ import main

    pack = yaml.safe_load(
        Path("examples/trajectory/so101_motion_pack.yaml").read_text()
    )
    pack["actuators"][axis]["unit"] = unit
    path = tmp_path / "pack.yaml"
    path.write_text(yaml.safe_dump(pack))
    monkeypatch.setattr(
        "sys.argv",
        [
            "profiler",
            "--cold-start",
            "--output",
            str(tmp_path / "run"),
            "--proposal-pack",
            str(path),
        ],
    )
    with pytest.raises(ValueError, match="rad.*normalized"):
        main()
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("failure", ["propose", "write_report"])
def test_failed_run_preserves_published_results(tmp_path, monkeypatch, failure):
    from anchor_bench.tasks.motion_design import __main__ as cli
    from anchor_bench.tasks.motion_design import report

    monkeypatch.setattr(
        "sys.argv", ["profiler", "--cold-start", "--output", str(tmp_path)]
    )
    cli.main()

    def snapshot():
        return {
            p.relative_to(tmp_path): p.read_bytes()
            for p in tmp_path.rglob("*")
            if p.is_file()
        }

    before = snapshot()

    def fail(*args, **kwargs):
        raise RuntimeError("failed after writing profiles")

    monkeypatch.setattr(cli if failure == "propose" else report, failure, fail)
    monkeypatch.setattr(
        "sys.argv",
        [
            "profiler",
            "--cold-start",
            "--output",
            str(tmp_path),
            "--run-label",
            "changed",
        ],
    )
    with pytest.raises(RuntimeError, match="failed after"):
        cli.main()
    assert snapshot() == before


def test_publish_rolls_back_midway(tmp_path, monkeypatch):
    from anchor_bench.tasks.motion_design.__main__ import publish_run

    dest = tmp_path / "saved"
    stage = tmp_path / "temp" / "run"
    for root in (dest, stage):
        (root / "motion_profiler").mkdir(parents=True)
        (root / "config.yaml").write_text(root.name)
        (root / "motion_profiler" / "fisher.json").write_text(root.name)
    (dest / "motion_profiler" / "proposed_motion.csv").write_text("prior")
    rename = Path.rename

    def fail(self, target):
        if self == stage / "config.yaml":
            raise OSError("interrupted")
        return rename(self, target)

    monkeypatch.setattr(Path, "rename", fail)
    with pytest.raises(OSError, match="interrupted"):
        publish_run(stage, dest)
    assert (dest / "config.yaml").read_text() == "saved"
    assert (dest / "motion_profiler" / "fisher.json").read_text() == "saved"
    assert (dest / "motion_profiler" / "proposed_motion.csv").read_text() == "prior"


def test_user_baseline_and_conditional_additions():
    design = load_design()
    assert len(design.baseline) == 5
    a, b, h = [
        Path(PREFIX + s + ".parquet") for s in ("train-a", "train-b", "heldout-c")
    ]
    assert choose_baseline([a, b, h], design).baseline == [a.name, b.name]
    assert choose_baseline([a, b, h], design, [b.name]).baseline == [b.name]
    for invalid in [[a.name, a.name], [h.name], ["unknown"]]:
        with pytest.raises(ValueError):
            choose_baseline([a, b, h], design, invalid)
    initial = np.diag([1000.0, 0.0, 0.0, 0.0, 0.0])[None]
    candidates = {
        "redundant": initial.copy(),
        "novel": np.diag([0.0, 10.0, 0.0, 0.0, 0.0])[None],
        "empty": np.zeros_like(initial),
    }
    picks = additions(initial, candidates, design)
    assert [p["name"] for p in picks] == ["novel", "redundant"]
    assert picks[0]["strongest_parameter"] == "damping"
    assert picks[0]["reduction_percent"] == pytest.approx(100 * (1 - 1 / np.sqrt(11)))
    assert picks[1]["logdet_gain"] == pytest.approx(np.log(2001 / 1001))
    assert initial[0, 1, 1] == 0


def _command_recording(times):
    return pd.DataFrame(
        [
            (i * 20_000_000, "A", f"{joint}/{field}", value)
            for i in times
            for joint in (*JOINTS, "jaw")
            for field, value in [("actual_q", 0.0), ("command_q", 0.01)]
        ],
        columns=pd.Index(["time_ns", "experiment", "field", "value"]),
    )


def test_exact_sample_after_gap_starts_new_window(tmp_path):
    path = tmp_path / (PREFIX + "train-gap.parquet")
    _command_recording([0, *range(12, 23)]).to_parquet(path)
    stats = Excitation()
    info = information(path, load_design(), stats=stats)
    assert stats.samples == 1
    np.testing.assert_allclose(info[:, 0, 0], 0.01)
    # Ten samples on each side cannot form a window across the gap.
    _command_recording([*range(10), *range(20, 30)]).to_parquet(path)
    with pytest.raises(ValueError, match="no continuous"):
        information(path, load_design())


@pytest.mark.parametrize("missing", [range(1, 30), [0], [14], [29]])
def test_incomplete_jaw_commands_rejected_before_export(tmp_path, missing):
    path = tmp_path / (PREFIX + "train-sparse.parquet")
    frame = _command_recording(range(30))
    skip = (frame.field == "jaw/command_q") & frame.time_ns.isin(
        [i * 20_000_000 for i in missing]
    )
    frame.loc[~skip].to_parquet(path)
    with pytest.raises(ValueError, match="jaw/command_q"):
        run([path], tmp_path)
    assert not list(tmp_path.glob("*.csv"))
