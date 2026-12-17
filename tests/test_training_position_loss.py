# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Physical and gradient checks for the short-window GRU objective."""

from __future__ import annotations

from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import torch
from pydantic import ValidationError

from anchor_bench.schema.training import TorquePositionLossConfig, TrainingConfig
from anchor_bench.tasks.train import FeatureNormalization, MappedTrainingSequence
from anchor_bench.tasks.train.position_loss import TorquePositionLoss, forecast_targets
from tests.test_training_task import _config_data


def _loss() -> TorquePositionLoss:
    return TorquePositionLoss(
        TorquePositionLossConfig(
            type="torque_position", delta=0.5, horizon_s=0.1, position_weight=4.0
        ),
        dt=0.05,
        outputs=FeatureNormalization("standard", (1.0,), (2.0,)),
    )


def test_position_loss_backpropagates_even_at_exact_torque() -> None:
    """A one-radian endpoint error must update the GRU despite zero Huber loss."""

    predictions = torch.zeros((1, 3, 1), requires_grad=True)
    # Normalized label, q, dq, effort offset, inverse mass. Bias cancels the
    # one-Nm output mean. Constant velocity reaches 0.2 rad instead of 1.2.
    targets = torch.tensor([[[0.0, 0.0, 2.0, -1.0, 1.0]] * 3])
    targets[0, -1, 1] = 1.2
    loss = _loss()(predictions, targets)
    assert loss.item() == pytest.approx(4.0)
    loss.backward()
    # Each of the first two quadrature weights is 0.0025. Output std is 2.
    torch.testing.assert_close(
        predictions.grad, torch.tensor([[[-0.04], [-0.04], [0.0]]])
    )


def test_position_uses_midpoint_inertia_and_unnormalized_effort() -> None:
    """Constant 3 Nm at inertia 2 produces 0.0075 rad in 100 ms from rest."""

    predictions = torch.ones((1, 3, 1))
    targets = torch.zeros((1, 3, 5))
    targets[0, :, 4] = torch.tensor([0.1, 0.5, 0.9])
    targets[0, -1, 1] = 0.0075
    # Only Huber(delta=0.5, error=1) remains.
    assert _loss()(predictions, targets).item() == pytest.approx(0.375)
    targets[0, :, 0] = 1
    assert _loss()(predictions, targets).item() == pytest.approx(0, abs=1e-12)


@pytest.mark.parametrize("residual", [False, True])
def test_targets_preserve_joint_order_and_drive_contract(residual: bool) -> None:
    """Known PD is added once for residual effort and omitted for full effort."""

    dynamics = Mock()
    dynamics.model.joint_label = ["a", "b"]
    dynamics.model.joint_qd_start.numpy.return_value = np.array([0, 1, 2])
    dynamics.model.joint_target_ke.numpy.return_value = np.array([10.0, 20.0])
    dynamics.model.joint_target_kd.numpy.return_value = np.array([2.0, 1.0])
    dynamics.model.joint_damping.numpy.return_value = np.array([0.5, 0.25])
    dynamics.model.joint_friction.numpy.return_value = np.array([0.1, 0.2])
    mass = np.array([[[2.0, 1.0], [1.0, 3.0]]])
    dynamics.evaluate.return_value = np.array([[1.0, 2.0]]), mass
    field = "torque_residual" if residual else "actual_effort"
    sequence = MappedTrainingSequence(
        experiment="test",
        name="arm",
        inputs=pd.DataFrame(
            {
                "a/actual_q": [0.2],
                "b/actual_q": [0.4],
                "a/actual_dq": [2.0],
                "b/actual_dq": [-1.0],
                "a/position_error": [-0.1],
                "b/position_error": [0.1],
            }
        ),
        targets=pd.DataFrame({f"b/{field}": [3.0], f"a/{field}": [1.0]}),
    )
    targets = forecast_targets(sequence, np.array([[0.0, 1.0]]), dynamics)
    dynamics.evaluate.assert_called_once_with(
        sequence.inputs, ["b", "a"], include_mass=True
    )
    np.testing.assert_allclose(targets[0, :6], [0, 1, 0.4, 0.2, -1, 2])
    expected = np.array([-0.55, -3.1])
    if residual:
        expected += [3.0, -5.0]
    np.testing.assert_allclose(targets[0, 6:8], expected)
    np.testing.assert_allclose(
        targets[0, 8:].reshape(2, 2) @ mass[0], np.eye(2), atol=1e-12
    )


@pytest.mark.parametrize("horizon", [0.005, 0.04, 0.1])
def test_forecast_requires_aligned_endpoints_inside_training_window(
    horizon: float,
) -> None:
    data = _config_data("unused.parquet")
    data["input_features"]["actual_dq"] = None
    data["training"]["loss"] = {
        "type": "torque_position",
        "delta": 1.0,
        "position_weight": 1.0,
        "horizon_s": horizon,
    }
    with pytest.raises(ValidationError, match="horizon_s"):
        TrainingConfig.model_validate(data)


def test_replay_selection_requires_a_position_validator_and_held_out_data() -> None:
    data = _config_data("unused.parquet")
    data["training"]["checkpoint"] = {
        "every_n_epochs": 1,
        "select_by": "newton_position_rmse",
    }
    with pytest.raises(ValidationError, match="newton_replay"):
        TrainingConfig.model_validate(data)
    validator = data["validation"]["validators"][0]
    validator.update(
        type="simulation", entrypoint="newton_replay", config={"signals": ["velocity"]}
    )
    with pytest.raises(ValidationError, match="position signal"):
        TrainingConfig.model_validate(data)
    validator["config"]["signals"].append("position")
    data["training"]["validation_ratio"] = 0.0
    with pytest.raises(ValidationError, match="validation experiments"):
        TrainingConfig.model_validate(data)
