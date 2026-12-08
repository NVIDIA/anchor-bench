# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import warnings
from copy import deepcopy

import pytest
from pydantic import ValidationError

from anchor_bench.schema.actuator_sys_id import (
    ActuatorSysIdConfig,
    PdControllerConfig,
)
from anchor_bench.schema.dataset import ParquetDatasetConfig


@pytest.fixture
def valid_config_data():
    return {
        "type": "actuator_sys_id",
        "joint_parameters": [
            {
                "names": ["hip", "knee"],
                "controller": {
                    "type": "pd",
                    "clamps": {
                        "effort_limit": 120.0,
                        "velocity_limit": 30.0,
                    },
                    "stiffness": {"lower": 1.0, "upper": 100.0, "initial": 20.0},
                    "damping": {"lower": 0.0, "upper": 10.0},
                },
                "parameters": {
                    "dry_friction": {"lower": 0.0, "upper": 1.0},
                    "viscous_friction": {"lower": 0.0, "upper": 1.0},
                    "armature": {"lower": 0.0, "upper": 0.1},
                },
            }
        ],
        "optimizer": {
            "type": "python-cmaes",
            "sigma": 0.5,
            "max_iterations": 100,
            "epsilon": 0.001,
        },
        "simulation": {
            "type": "newton",
            "usd_path": "assets/robots/test.usd",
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
        "dataset": {
            "type": "parquet",
            "source": "runs/actuator.parquet",
            "resampling": {
                "type": "uniform",
                "dt": 0.005,
            },
        },
    }


def test_model_matches_schema_and_applies_defaults(valid_config_data):
    config = ActuatorSysIdConfig.model_validate(valid_config_data)

    assert config.type == "actuator_sys_id"
    assert config.num_envs == 64
    assert config.buffer_time == 0.0
    assert isinstance(config.dataset, ParquetDatasetConfig)
    assert config.dataset.source == "runs/actuator.parquet"
    assert config.dataset.joint_name_mapping == {}
    assert config.dataset.feature_name_mapping == {}
    assert config.dataset.resampling.dt == 0.005
    assert isinstance(config.joint_parameters[0].controller, PdControllerConfig)
    assert config.joint_parameters[0].controller.delay_duration_ms == 0
    assert config.simulation.solver.settings["integrator"] == "implicitfast"
    assert config.mlops is None


def test_model_accepts_optional_mlops_configuration(valid_config_data):
    data = deepcopy(valid_config_data)
    data["mlops"] = {
        "backend": "custom",
        "experiment_name": "actuator-identification",
        "run_name": "so101-baseline",
        "options": {"mode": "offline"},
    }
    data["description"] = "Identify the SO-101 arm actuators."
    data["tags"] = ["so101", "baseline"]

    config = ActuatorSysIdConfig.model_validate(data)

    assert config.mlops is not None
    assert config.mlops.backend == "custom"
    assert config.mlops.experiment_name == "actuator-identification"
    assert config.mlops.run_name == "so101-baseline"
    assert config.mlops.options == {"mode": "offline"}
    assert config.description == "Identify the SO-101 arm actuators."
    assert config.tags == ["so101", "baseline"]


def test_model_accepts_parquet_to_usd_joint_name_mapping(valid_config_data):
    data = deepcopy(valid_config_data)
    data["dataset"]["joint_name_mapping"] = {
        "recorded_hip": "/robot/joints/hip",
        "recorded_knee": "/robot/joints/knee",
    }

    config = ActuatorSysIdConfig.model_validate(data)

    assert config.dataset.joint_name_mapping == {
        "recorded_hip": "/robot/joints/hip",
        "recorded_knee": "/robot/joints/knee",
    }


def test_model_rejects_extra_properties(valid_config_data):
    data = deepcopy(valid_config_data)
    data["unexpected"] = True

    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ActuatorSysIdConfig.model_validate(data)


def test_model_rejects_duplicate_joint_names(valid_config_data):
    data = deepcopy(valid_config_data)
    data["joint_parameters"][0]["names"] = ["hip", "hip"]

    with pytest.raises(ValidationError, match="joint names must be unique"):
        ActuatorSysIdConfig.model_validate(data)


def test_model_rejects_initial_outside_bound(valid_config_data):
    data = deepcopy(valid_config_data)
    data["joint_parameters"][0]["parameters"]["armature"]["initial"] = 1.0

    with pytest.raises(ValidationError, match="initial must lie between"):
        ActuatorSysIdConfig.model_validate(data)


def test_model_rejects_coerced_integer(valid_config_data):
    data = deepcopy(valid_config_data)
    data["num_envs"] = "64"

    with pytest.raises(ValidationError):
        ActuatorSysIdConfig.model_validate(data)


def test_model_requires_at_least_two_cmaes_environments(valid_config_data):
    data = deepcopy(valid_config_data)
    data["num_envs"] = 1

    with pytest.raises(ValidationError, match="greater than or equal to 2"):
        ActuatorSysIdConfig.model_validate(data)


def test_model_rejects_negative_actuator_parameter_bounds(valid_config_data):
    data = deepcopy(valid_config_data)
    data["joint_parameters"][0]["parameters"]["armature"]["lower"] = -0.1

    with pytest.raises(ValidationError, match="bounds must be nonnegative: armature"):
        ActuatorSysIdConfig.model_validate(data)


def test_controller_rejects_null(valid_config_data):
    data = deepcopy(valid_config_data)
    data["joint_parameters"][0]["controller"] = None

    with pytest.raises(ValidationError):
        ActuatorSysIdConfig.model_validate(data)


def test_model_rejects_dataset_control_timestep_mismatch(valid_config_data):
    data = deepcopy(valid_config_data)
    data["dataset"]["resampling"]["dt"] = 0.01

    with pytest.raises(ValidationError, match="resampling dt must match"):
        ActuatorSysIdConfig.model_validate(data)


def test_model_rejects_non_finite_numbers(valid_config_data):
    data = deepcopy(valid_config_data)
    data["optimizer"]["sigma"] = float("nan")

    with pytest.raises(ValidationError):
        ActuatorSysIdConfig.model_validate(data)


def test_solver_settings_default_to_empty(valid_config_data):
    valid_config_data["joint_parameters"][0]["parameters"]["armature"] = {
        "lower": 0.0,
        "upper": 0.0,
    }
    valid_config_data["simulation"]["solver"] = {"type": "vbd"}
    with pytest.warns(UserWarning, match="VBD native PD ignores"):
        config = ActuatorSysIdConfig.model_validate(valid_config_data)
    assert config.simulation.solver.type == "vbd"
    assert config.simulation.solver.settings == {}


@pytest.mark.parametrize(
    ("solver", "implementation", "warning_prefixes"),
    [
        ("warp_mujoco", "native", []),
        ("warp_mujoco", "external_implicit", ["external_implicit:"]),
        ("vbd", "external_implicit", ["external_implicit:"]),
    ],
)
def test_supported_controllers_report_only_applicable_warnings(
    valid_config_data, solver, implementation, warning_prefixes
):
    valid_config_data["joint_parameters"][0]["parameters"]["armature"] = {
        "lower": 0.0,
        "upper": 0.0,
    }
    valid_config_data["simulation"]["solver"] = {"type": solver}
    valid_config_data["joint_parameters"][0]["controller"]["implementation"] = (
        implementation
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ActuatorSysIdConfig.model_validate(valid_config_data)

    assert len(caught) == len(warning_prefixes)
    for warning, prefix in zip(caught, warning_prefixes, strict=True):
        assert str(warning.message).startswith(prefix)


def test_vbd_warns_for_each_native_controller_group(valid_config_data):
    valid_config_data["joint_parameters"][0]["parameters"]["armature"] = {
        "lower": 0.0,
        "upper": 0.0,
    }
    valid_config_data["simulation"]["solver"] = {"type": "vbd"}
    template = valid_config_data["joint_parameters"][0]
    valid_config_data["joint_parameters"] = []
    for joint, implementation in [
        ("hip", "native"),
        ("knee", "external_implicit"),
        ("ankle", "native"),
    ]:
        group = deepcopy(template)
        group["names"] = [joint]
        group["controller"]["implementation"] = implementation
        valid_config_data["joint_parameters"].append(group)

    with pytest.warns(UserWarning, match="VBD native PD ignores") as caught:
        ActuatorSysIdConfig.model_validate(valid_config_data)

    assert len(caught) == 3
    native_warnings = [
        warning
        for warning in caught
        if str(warning.message).startswith("VBD native PD ignores")
    ]
    assert sum(str(w.message).startswith("external_implicit:") for w in caught) == 1
    for warning, joint in zip(native_warnings, ["hip", "ankle"], strict=True):
        message = str(warning.message)
        assert f"joints {joint}" in message
        assert "controller.clamps.effort_limit" in message
        assert "controller.clamps.velocity_limit" in message


@pytest.mark.parametrize(
    "field", ["integrator", "solver_iterations", "line_search_iterations"]
)
def test_old_mujoco_solver_fields_point_to_settings(valid_config_data, field):
    valid_config_data["simulation"]["solver"] = {"type": "warp_mujoco", field: 5}
    with pytest.raises(ValidationError, match="simulation.solver.settings"):
        ActuatorSysIdConfig.model_validate(valid_config_data)


def test_controller_implementation_defaults_to_native(valid_config_data):
    config = ActuatorSysIdConfig.model_validate(valid_config_data)
    assert config.joint_parameters[0].controller.implementation == "native"


@pytest.mark.parametrize("batch_size", [0, -1])
def test_model_rejects_nonpositive_trajectory_batch_size(valid_config_data, batch_size):
    valid_config_data["trajectory_batch_size"] = batch_size
    with pytest.raises(ValidationError, match="greater than or equal to 1"):
        ActuatorSysIdConfig.model_validate(valid_config_data)


@pytest.mark.parametrize("batch_size", [None, 1, 100])
def test_model_accepts_trajectory_batch_size(valid_config_data, batch_size):
    valid_config_data["trajectory_batch_size"] = batch_size
    assert (
        ActuatorSysIdConfig.model_validate(valid_config_data).trajectory_batch_size
        == batch_size
    )


@pytest.mark.parametrize("mode", [None, "local", "block_sparse_typo"])
@pytest.mark.parametrize(
    "bounds", [{"lower": 0.0, "upper": 0.8}, {"lower": 0.2, "upper": 0.2}]
)
def test_vbd_warns_when_armature_is_ignored(valid_config_data, mode, bounds):
    valid_config_data["simulation"]["solver"] = {
        "type": "vbd",
        "settings": {} if mode is None else {"rigid_articulation_solve": mode},
    }
    group = valid_config_data["joint_parameters"][0]
    group["controller"]["implementation"] = "external_implicit"
    group["parameters"]["armature"] = bounds
    with pytest.warns(UserWarning, match="VBD.*ignores.*armature.*hip, knee"):
        ActuatorSysIdConfig.model_validate(valid_config_data)


@pytest.mark.parametrize("mode", ["block_sparse_joints", "block_sparse_levels"])
def test_vbd_sparse_modes_do_not_warn_about_armature(valid_config_data, mode):
    valid_config_data["simulation"]["solver"] = {
        "type": "vbd",
        "settings": {"rigid_articulation_solve": mode},
    }
    valid_config_data["joint_parameters"][0]["controller"]["implementation"] = (
        "external_implicit"
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ActuatorSysIdConfig.model_validate(valid_config_data)
    assert len(caught) == 1
    assert str(caught[0].message).startswith("external_implicit:")
