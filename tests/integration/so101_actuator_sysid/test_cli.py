# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# pyright: reportAttributeAccessIssue=false

"""End-to-end CLI coverage for SO-101 actuator system identification."""

import csv
import math
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest
import yaml
from pxr import Usd, UsdPhysics

from anchor_bench.schema.actuator_sys_id import ActuatorSysIdConfig
from anchor_bench.schema.dataset import HuggingFaceDatasetSource
from anchor_bench.schema.parse import parse
from anchor_bench.tasks.actuator_sys_id.dataset import load_trajectories
from tests.integration.cli_runner import CliResult
from tests.integration.usd_trajectory import (
    usd_trajectory_accuracy,
    usd_trajectory_mse,
)

# The OpenUSD extension modules do not publish complete Python type information.

pytestmark = pytest.mark.integration

TEST_DIRECTORY = Path(__file__).parent
REPOSITORY = TEST_DIRECTORY.parents[2]
CONFIG_PATH = REPOSITORY / "examples" / "system_identification" / "so101.yaml"
SOURCE_USD_PATH = REPOSITORY / "assets" / "robots" / "so101" / "files" / "so101.usd"
EVALUATION_DATASET_PATH = (
    "data/so101_arm_50motion/so101-sysid-50motion-heldout-square-pattern.parquet"
)
EXPECTED_ARTIFACTS = (
    ".completed",
    "best_params.yaml",
    "optimization_log.csv",
    "run_summary.yaml",
    "identified.usda",
)


def test_runs_actuator_sysid_config(
    run_cli: Callable[[Sequence[str]], CliResult],
    tmp_path: Path,
) -> None:
    """Identify SO-101 and evaluate held-out data from the training revision."""

    raw_config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    # Check the original CMA-ES export against the last generation in isolation.
    raw_config["optimizer"]["refinement"] = None
    raw_config["optimizer"]["max_iterations"] = 2
    raw_config["num_envs"] = 6
    smoke_config_path = tmp_path / "so101.yaml"
    smoke_config_path.write_text(
        yaml.safe_dump(raw_config, sort_keys=False),
        encoding="utf-8",
    )

    config = parse(smoke_config_path)
    assert isinstance(config, ActuatorSysIdConfig)
    assert isinstance(config.dataset.source, HuggingFaceDatasetSource)
    evaluation_source = config.dataset.source.model_copy(
        update={"paths": [EVALUATION_DATASET_PATH]}
    )
    output_directory = tmp_path / "output"
    joint_names = [joint for group in config.joint_parameters for joint in group.names]
    trajectories = load_trajectories(config.dataset, joint_names=joint_names)
    assert [trajectory.experiment for trajectory in trajectories] == [
        "so101-sysid-50motion-train-random-waypoints",
        "so101-sysid-50motion-train-staircase-motion",
        "so101-sysid-50motion-train-wave-motion",
    ]

    result = run_cli(
        [
            "--config",
            str(smoke_config_path),
            "--force",
            "--output",
            str(output_directory),
        ]
    )

    assert result.exit_code == 0, result.stderr or result.stdout
    assert all(
        (output_directory / artifact).is_file() for artifact in EXPECTED_ARTIFACTS
    )
    assert "Calibration position error" in result.stderr
    assert "Selected stage=cmaes" in result.stderr
    with (output_directory / "stage_comparison.csv").open() as stream:
        stages = list(csv.DictReader(stream))
    source = stages.pop(0)
    assert source["stage"] == "source" and source["selected"] == "False"
    source_mse = usd_trajectory_mse(SOURCE_USD_PATH, config.dataset.source, config)
    assert float(source["position_mse"]) == pytest.approx(
        source_mse, rel=1e-4, abs=1e-7
    )
    assert [row["status"] for row in stages] == ["global fit", "disabled", "disabled"]
    assert stages[1]["position_mse"] == stages[2]["position_mse"] == ""
    identified_stage = Usd.Stage.Open(str(output_directory / "identified.usda"))
    assert identified_stage is not None
    identified_joints = {
        prim.GetName(): prim
        for prim in identified_stage.Traverse()
        if prim.IsA(UsdPhysics.Joint)
    }
    clamps_by_joint = {
        joint_name: group.controller.clamps
        for group in config.joint_parameters
        for joint_name in group.names
    }
    for joint_name in joint_names:
        joint = identified_joints[joint_name]
        drive = UsdPhysics.DriveAPI.Get(joint, "angular")
        assert drive.GetMaxForceAttr().Get() == pytest.approx(
            float(clamps_by_joint[joint_name].effort_limit)
        )
        assert joint.GetAttribute("newton:velocityLimit").Get() == pytest.approx(
            float(clamps_by_joint[joint_name].velocity_limit) / (math.pi / 180.0)
        )
    with (output_directory / "optimization_log.csv").open(
        newline="",
        encoding="utf-8",
    ) as stream:
        best_scores = [float(row["best_mse"]) for row in csv.DictReader(stream)]
    exported_mse = usd_trajectory_mse(
        output_directory / "identified.usda",
        config.dataset.source,
        config,
    )
    assert exported_mse == pytest.approx(best_scores[-1], rel=1.0e-4, abs=1.0e-7)

    source_accuracy = usd_trajectory_accuracy(
        SOURCE_USD_PATH,
        evaluation_source,
        config,
    )
    identified_accuracy = usd_trajectory_accuracy(
        output_directory / "identified.usda",
        evaluation_source,
        config,
    )

    assert identified_accuracy > source_accuracy, (
        f"identified USD accuracy ({identified_accuracy:.6f}%) did not exceed "
        f"source USD accuracy ({source_accuracy:.6f}%)"
    )
