# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import csv
import logging
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import yaml

from anchor_bench.core.simulation.newton_solvers import get_solver_adapter
from anchor_bench.core.task_runner import TaskRunner
from anchor_bench.errors import AnchorBenchError, DatasetAlignmentError
from anchor_bench.mlops import MLOpsRun, bind_active_run
from anchor_bench.schema.actuator_sys_id import ActuatorSysIdConfig
from anchor_bench.tasks.actuator_sys_id import task as task_module
from anchor_bench.tasks.actuator_sys_id.artifacts import write_artifacts
from anchor_bench.tasks.actuator_sys_id.dataset import load_trajectories
from anchor_bench.tasks.actuator_sys_id.model import GenerationRecord, Trajectory
from anchor_bench.tasks.actuator_sys_id.objective import PopulationEvaluator
from anchor_bench.tasks.actuator_sys_id.optimizer import OptimizationStep
from anchor_bench.tasks.actuator_sys_id.refinement import RefinementRound
from anchor_bench.tasks.actuator_sys_id.task import ActuatorSysIdTask


def _config(tmp_path, **overrides):
    data = {
        "type": "actuator_sys_id",
        "joint_parameters": [
            {
                "names": ["hip"],
                "controller": {
                    "type": "pd",
                    "clamps": {
                        "effort_limit": 120.0,
                        "velocity_limit": 30.0,
                    },
                    "stiffness": {
                        "lower": 10.0,
                        "upper": 30.0,
                        "initial": 15.0,
                    },
                    "damping": {"lower": 0.0, "upper": 10.0},
                },
                "parameters": {
                    "dry_friction": {"lower": 0.0, "upper": 1.0},
                    "viscous_friction": {"lower": 0.0, "upper": 2.0},
                    "armature": {"lower": 0.0, "upper": 0.1},
                },
            }
        ],
        "optimizer": {
            "type": "python-cmaes",
            "sigma": 0.5,
            "max_iterations": 2,
            "epsilon": 0.001,
        },
        "simulation": {
            "type": "newton",
            "usd_path": str(tmp_path / "robot.usd"),
            "physics_freq": 1000,
            "control_freq": 200,
            "render_freq": 60,
            "solver": {
                "type": "warp_mujoco",
                "settings": {
                    "solver": "newton",
                    "integrator": "implicitfast",
                    "iterations": 10,
                    "ls_iterations": 4,
                },
            },
        },
        "num_envs": 2,
        "output_dir": str(tmp_path / "output"),
        "dataset": {
            "type": "parquet",
            "source": "actuator.parquet",
            "resampling": {"type": "uniform", "dt": 0.005},
        },
    }
    data.update(overrides)
    return ActuatorSysIdConfig.model_validate(data)


def test_load_trajectories_aligns_commanded_and_measured_data(
    tmp_path,
    monkeypatch,
):
    index = pd.MultiIndex.from_tuples(
        [("wave", 0), ("wave", 5_000_000)],
        names=["experiment", "time_ns"],
    )
    dataset = pd.DataFrame(
        {
            "hip/command_q": [0.0, 1.0],
            "hip/actual_q": [0.1, 0.8],
        },
        index=index,
    )

    def fake_load(
        path,
        *,
        dt,
        dataset_tracker,
        dataset_name,
        dataset_context,
        upload_dataset,
        joint_name_mapping,
        feature_name_mapping,
    ):
        assert path == "actuator.parquet"
        assert dt == 0.005
        assert dataset_tracker is None
        assert dataset_name == "system-identification-dataset"
        assert dataset_context == "system-identification"
        assert upload_dataset is False
        assert joint_name_mapping == {}
        assert feature_name_mapping == {}
        return dataset

    monkeypatch.setattr(
        "anchor_bench.tasks.actuator_sys_id.dataset.DatasetLoader.load",
        fake_load,
    )

    trajectories = load_trajectories(
        _config(tmp_path).dataset,
        joint_names=["hip"],
    )

    assert len(trajectories) == 1
    np.testing.assert_allclose(
        trajectories[0].commanded_position,
        [[0.0], [1.0]],
    )
    np.testing.assert_allclose(
        trajectories[0].measured_position,
        [[0.1], [0.8]],
    )


def test_load_trajectories_maps_parquet_joint_names_to_usd_names(tmp_path):
    rows = []
    for field, values in (
        ("recorded_hip/command_q", [0.0, 1.0]),
        ("recorded_hip/actual_q", [0.1, 0.8]),
    ):
        rows.extend(
            {
                "time_ns": timestamp,
                "experiment": "wave",
                "field": field,
                "value": value,
            }
            for timestamp, value in zip((0, 5_000_000), values)
        )
    source = tmp_path / "mapped.parquet"
    pd.DataFrame(rows).to_parquet(source, index=False)
    config = _config(
        tmp_path,
        dataset={
            "type": "parquet",
            "source": str(source),
            "joint_name_mapping": {"recorded_hip": "hip"},
            "resampling": {"type": "uniform", "dt": 0.005},
        },
    )

    trajectories = load_trajectories(config.dataset, joint_names=["hip"])

    assert trajectories[0].joint_names == ["hip"]
    np.testing.assert_allclose(
        trajectories[0].commanded_position,
        [[0.0], [1.0]],
    )
    np.testing.assert_allclose(
        trajectories[0].measured_position,
        [[0.1], [0.8]],
    )


def test_load_trajectories_supports_multiple_globbed_parquet_files(tmp_path):
    for name, experiment, offset in (
        ("train-a.parquet", "wave-a", 0.0),
        ("train-b.parquet", "wave-b", 1.0),
    ):
        rows = []
        for field, values in (
            ("hip/command_q", [offset, offset + 1.0]),
            ("hip/actual_q", [offset + 0.1, offset + 0.8]),
        ):
            rows.extend(
                {
                    "time_ns": timestamp,
                    "experiment": experiment,
                    "field": field,
                    "value": value,
                }
                for timestamp, value in zip((0, 5_000_000), values)
            )
        pd.DataFrame(rows).to_parquet(tmp_path / name, index=False)

    config = _config(
        tmp_path,
        dataset={
            "type": "parquet",
            "source": str(tmp_path / "train-*.parquet"),
            "resampling": {"type": "uniform", "dt": 0.005},
        },
    )

    trajectories = load_trajectories(config.dataset, joint_names=["hip"])

    assert [trajectory.experiment for trajectory in trajectories] == [
        "wave-a",
        "wave-b",
    ]
    np.testing.assert_allclose(
        trajectories[1].commanded_position,
        [[1.0], [2.0]],
    )


def test_load_trajectories_rejects_an_episode_without_a_transition(
    tmp_path,
    monkeypatch,
):
    dataset = pd.DataFrame(
        {"hip/command_q": [0.0], "hip/actual_q": [0.1]},
        index=pd.MultiIndex.from_tuples(
            [("wave", 0)],
            names=["experiment", "time_ns"],
        ),
    )
    monkeypatch.setattr(
        "anchor_bench.tasks.actuator_sys_id.dataset.DatasetLoader.load",
        lambda *args, **kwargs: dataset,
    )

    with pytest.raises(DatasetAlignmentError, match="at least two aligned samples"):
        load_trajectories(_config(tmp_path).dataset, joint_names=["hip"])


@pytest.mark.parametrize(
    "folder", [".", "stages/cmaes", "stages/hybrid", "stages/adaptive"]
)
def test_force_preserves_input_model_and_previous_run(tmp_path, folder):
    output = tmp_path / "output"
    source = output / folder / "identified.usda"
    source.parent.mkdir(parents=True)
    source.write_text("previous model")
    (output / ".completed").touch()
    (output / "config.yaml").write_text("previous config")
    (output / "stage_comparison.csv").write_text("previous scores")
    config = _config(tmp_path)
    config.simulation.usd_path = str(source)
    config.optimizer.refinement = None
    path = tmp_path / "rerun.yaml"
    path.write_text(yaml.safe_dump(config.model_dump(mode="json")))

    with pytest.raises(AnchorBenchError, match="source USD"):
        TaskRunner().run(str(path), output=output, force=True)

    assert source.read_text() == "previous model"
    assert (output / ".completed").is_file()
    assert (output / "config.yaml").read_text() == "previous config"
    assert (output / "stage_comparison.csv").read_text() == "previous scores"


@pytest.mark.parametrize("link", ["symlink", "hardlink"])
def test_preflight_rejects_alias_of_source_model(tmp_path, link):
    config = _config(tmp_path)
    source = tmp_path / "robot.usd"
    source.touch()
    task = ActuatorSysIdTask(config)
    task.validate_output_preflight(tmp_path)
    destination = tmp_path / "identified.usda"
    if link == "symlink":
        destination.symlink_to(source)
    else:
        destination.hardlink_to(source)
    with pytest.raises(AnchorBenchError, match="source USD"):
        task.validate_output_preflight(tmp_path)


def test_task_runs_optimization_and_writes_artifacts(tmp_path, monkeypatch):
    config = _config(tmp_path)
    config.optimizer.refinement = None
    trajectory = Trajectory(
        experiment="wave",
        joint_names=["hip"],
        commanded_position=np.asarray([[0.0], [1.0]]),
        measured_position=np.asarray([[0.1], [0.8]]),
    )

    class FakeEvaluator(PopulationEvaluator):
        def evaluate(self, population, trajectories):
            assert len(population) == config.num_envs
            assert trajectories == (trajectory,)
            return np.asarray([1.0, 0.25])

    class FakeOptimizer:
        def __init__(self):
            self.converged = False
            self.best_score = float("inf")
            self.best_candidate = np.zeros(5)

        def step(self, objective):
            population = np.asarray(
                [
                    [-1.0, -1.0, -1.0, -1.0, -1.0],
                    [0.0, 0.0, 0.0, 0.0, 0.0],
                ]
            )
            scores = objective.evaluate(population)
            best_index = int(np.argmin(scores))
            self.best_score = float(scores[best_index])
            self.best_candidate = population[best_index]
            self.converged = True
            return OptimizationStep(
                iteration=0,
                scores=scores,
                best_score=self.best_score,
                converged=True,
            )

    output_directory = tmp_path / "task-output"
    output_directory.mkdir()
    written = {}

    def write(output_dir, **values):
        assert output_dir == output_directory
        written.update(values)

    monkeypatch.setattr(
        task_module, "load_trajectories", lambda *args, **kwargs: [trajectory]
    )
    monkeypatch.setattr(task_module, "create_optimizer", lambda *args: FakeOptimizer())
    requested_context = {}

    class FakeContext:
        def create_sysid_evaluator(self, task_config, parameter_space):
            assert task_config is config
            return FakeEvaluator()

    def create_context(backend, usd_path, *, fixed_base):
        requested_context.update(
            backend=backend, usd_path=usd_path, fixed_base=fixed_base
        )
        return FakeContext()

    monkeypatch.setattr(task_module, "create_simulation_context", create_context)
    monkeypatch.setattr(task_module, "write_artifacts", write)

    mlops_run = Mock(spec=MLOpsRun)
    with bind_active_run(mlops_run):
        result = ActuatorSysIdTask(config).run(output_directory)

    assert result == output_directory
    assert written["best_mse"] == pytest.approx(0.25)
    assert written["summary_fields"]["selected_stage"] == "cmaes"
    assert [row["status"] for row in written["summary_fields"]["stages"]] == [
        "global fit",
        "disabled",
        "disabled",
    ]
    assert requested_context == {
        "backend": "newton",
        "usd_path": config.simulation.usd_path,
        "fixed_base": True,
    }
    # The base evaluator exports no model unless the simulator overrides it.
    assert written["identified_usd_path"] is None
    assert written["best_parameters"]["hip"]["stiffness"] == pytest.approx(20.0)
    assert written["history"] == [
        GenerationRecord(generation=0, best_mse=0.25, population_mean_mse=0.625)
    ]
    mlops_run.log_metrics.assert_called_once_with(
        {
            "optimization/best_mse": 0.25,
            "optimization/iteration_best_mse": 0.25,
            "optimization/population_mean_mse": 0.625,
        },
        step=0,
    )
    mlops_run.log_artifact.assert_called_once_with(
        output_directory,
        collection="sysid-output",
        artifact_type="actuator-sysid",
    )


def test_task_exports_refined_fit_and_records_bound_changes(
    tmp_path, monkeypatch, caplog
):
    caplog.set_level(logging.INFO)
    config = _config(
        tmp_path,
        num_envs=6,
        optimizer={
            "type": "python-cmaes",
            "sigma": 0.25,
            "epsilon": 0.001,
            "max_iterations": 1,
        },
    )
    trajectory = Trajectory("wave", ["hip"], np.zeros((2, 1)), np.zeros((2, 1)))
    monkeypatch.setattr(
        task_module, "load_trajectories", lambda *args, **kwargs: [trajectory]
    )
    exported = {}

    class Evaluator(PopulationEvaluator):
        def evaluate(self, population, trajectories):
            return np.mean(self.residuals(population, trajectories) ** 2, axis=0)

        def residuals(self, population, trajectories):
            assert list(trajectories) == [trajectory]
            target = {
                "stiffness": 36.0,
                "damping": 5.0,
                "armature": 0.05,
                "dry_friction": 0.4,
                "viscous_friction": 1.0,
            }
            return np.array(
                [[c["hip"][k] - v for k, v in target.items()] for c in population]
            ).T

        def export_model(self, best, output_dir):
            exported.update(best)

    context = Mock()
    context.create_sysid_evaluator.return_value = Evaluator()
    monkeypatch.setattr(
        task_module, "create_simulation_context", lambda *args, **kwargs: context
    )
    ActuatorSysIdTask(config).run(tmp_path)
    summary = yaml.safe_load((tmp_path / "run_summary.yaml").read_text())
    best = yaml.safe_load((tmp_path / "best_params.yaml").read_text())
    assert exported == best["parameters"]
    assert best["parameters"]["hip"]["stiffness"] == pytest.approx(36.0)
    assert summary["best_mse"] == best["best_mse"] < 1.0e-10
    assert summary["cmaes_best_mse"] > summary["best_mse"]
    assert summary["selected_stage"] == "adaptive"
    for label in (
        "CMA-ES",
        "Hybrid (fixed)",
        "Adaptive bounds",
        "Selected stage=adaptive",
    ):
        assert label in caplog.text
    with (tmp_path / "stage_comparison.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [row["stage"] for row in rows] == ["cmaes", "hybrid", "adaptive"]
    assert [row["selected"] for row in rows] == ["False", "False", "True"]
    for row, stage in zip(rows, summary["stages"], strict=True):
        data = yaml.safe_load(
            (tmp_path / "stages" / row["stage"] / "best_params.yaml").read_text()
        )
        assert data["best_mse"] == float(row["position_mse"]) == stage["position_mse"]
        assert float(row["position_rmse"]) ** 2 == pytest.approx(data["best_mse"])
    assert float(rows[0]["position_mse"]) == summary["cmaes_best_mse"]
    assert float(rows[1]["position_mse"]) == summary["refinement"][0]["best_mse"]
    assert float(rows[2]["position_mse"]) == best["best_mse"]
    assert summary["refinement"][1]["changes"] == [
        {
            "joint": "hip",
            "parameter": "stiffness",
            "side": "upper",
            "previous": 30.0,
            "proposed": 45.0,
        }
    ]


def test_source_is_reference_only_even_when_it_has_the_lowest_error(tmp_path):
    export = Mock(return_value=None)
    summary = task_module.write_stage_comparison(
        tmp_path, {"hip": {"stiffness": 20.0}}, 0.25, [], None, export, source_mse=0.0
    )
    assert summary["selected_stage"] == "cmaes"
    with (tmp_path / "stage_comparison.csv").open() as stream:
        source, cmaes, *_ = csv.DictReader(stream)
    assert source["stage"] == "source" and source["selected"] == "False"
    assert float(source["position_rmse"]) == 0.0
    assert cmaes["selected"] == "True"
    assert not (tmp_path / "stages" / "source").exists()
    export.assert_called_once()


def test_stage_comparison_distinguishes_no_improvement_from_no_retry(tmp_path):
    config = _config(tmp_path)
    candidate = {"hip": {"stiffness": 20.0}}
    export = Mock(return_value=None)
    task_module.write_stage_comparison(
        tmp_path,
        candidate,
        0.25,
        [RefinementRound([], 1, 0.30, False, 0.25, candidate)],
        config.optimizer.refinement,
        export,
    )
    with (tmp_path / "stage_comparison.csv").open() as stream:
        baseline, hybrid, adaptive = csv.DictReader(stream)
    assert baseline["selected"] == "True"
    assert hybrid["status"] == "kept previous fit"
    assert float(hybrid["position_mse"]) == 0.25
    assert adaptive["status"] == "no eligible bounds"
    assert adaptive["position_mse"] == ""
    assert not (tmp_path / "stages" / "adaptive").exists()
    assert export.call_count == 2

    folder = tmp_path / "stages" / "hybrid"
    (folder / "identified.usda").write_text("old model")
    (folder / "notes.txt").write_text("user notes")
    task_module.write_stage_comparison(tmp_path, candidate, 0.25, [], None, export)
    assert not (folder / "best_params.yaml").exists()
    assert not (folder / "identified.usda").exists()
    assert (folder / "notes.txt").read_text() == "user notes"


def test_writes_fitted_parameters_and_generation_history(tmp_path):
    candidate = {
        "hip": {
            "stiffness": 20.0,
            "damping": 5.0,
            "armature": 0.05,
            "dry_friction": 0.5,
            "viscous_friction": 1.0,
        }
    }

    output_dir = tmp_path / "output"
    output_dir.mkdir()
    identified_usd_path = output_dir / "identified.usda"
    result = write_artifacts(
        output_dir,
        best_parameters=candidate,
        best_mse=0.125,
        history=[GenerationRecord(0, 0.125, 0.5)],
        identified_usd_path=identified_usd_path,
        summary_fields={
            "solver": {
                "type": "warp_mujoco",
                "settings": {"model": "NOT SET: set by the simulation context"},
            }
        },
    )

    document = yaml.safe_load(result.best_parameters_path.read_text())
    assert document["metric"] == "position_mse"
    assert document["parameters"] == candidate
    assert "0,0.125,0.5" in result.optimization_log_path.read_text()
    assert result.run_summary_path.is_file()
    summary = yaml.safe_load(result.run_summary_path.read_text())
    assert summary["solver"]["settings"]["model"].startswith("NOT SET: ")
    assert result.identified_usd_path == identified_usd_path


@pytest.mark.parametrize(
    ("solver_type", "settings", "message"),
    [
        ("warp-mujoco", {}, "Unknown Newton solver"),
        ("warp_mujoco", {"ls_iteration": 2}, r"settings\.ls_iteration"),
    ],
)
def test_solver_errors_fail_before_dataset_loading(
    tmp_path, monkeypatch, solver_type, settings, message
):
    config = _config(tmp_path)
    config.simulation.solver.type = solver_type
    config.simulation.solver.settings = settings

    class Context:
        def create_sysid_evaluator(self, task_config, parameter_space):
            solver = task_config.simulation.solver
            get_solver_adapter(solver.type).match_settings(solver.settings)
            raise AssertionError("Invalid solver configuration was accepted")

    def unexpected_dataset_load(*args, **kwargs):
        raise AssertionError("Dataset accessed before solver validation")

    # Skip native model construction, but keep adapter validation and task ordering real.
    monkeypatch.setattr(
        task_module, "create_simulation_context", lambda *a, **k: Context()
    )
    monkeypatch.setattr(task_module, "load_trajectories", unexpected_dataset_load)
    with pytest.raises(ValueError, match=message):
        ActuatorSysIdTask(config).run(tmp_path)
