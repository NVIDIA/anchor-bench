# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Differentiable short-window forecasts using dynamics at measured states."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor, nn

from anchor_bench.schema.training import TorquePositionLossConfig
from anchor_bench.tasks.train.data_processors.gru import (
    RecordedDynamics,
    _joint_parameters,
)
from anchor_bench.tasks.train.normalization import FeatureNormalization
from anchor_bench.tasks.train.utils import friction_torque, solver_pd

if TYPE_CHECKING:
    from anchor_bench.tasks.train.task import MappedTrainingSequence


def forecast_targets(
    sequence: MappedTrainingSequence,
    torque: np.ndarray,
    dynamics: RecordedDynamics,
) -> np.ndarray:
    """Pack fixed physics alongside torque labels for slicing into aligned windows.

    Only the torque labels use the fitted output normalization. The state and
    dynamics remain in physical units, independent of model input augmentation.
    """

    joints = [column.rsplit("/", 1)[0] for column in sequence.targets.columns]

    def feature(name: str) -> np.ndarray:
        return sequence.inputs[[f"{joint}/{name}" for joint in joints]].to_numpy(
            dtype=np.float64
        )

    def parameters(name: str) -> np.ndarray:
        values = _joint_parameters(dynamics.model, joints, name)
        return np.asarray([values[joint] for joint in joints])

    q, dq = feature("actual_q"), feature("actual_dq")
    bias, mass = dynamics.evaluate(sequence.inputs, joints, include_mass=True)
    assert mass is not None
    # As in replay, residual outputs act alongside the USD drive. Full torque
    # replaces that drive. Passive loads oppose motion in both cases.
    offset = -bias - friction_torque(
        dq, parameters("joint_friction"), parameters("joint_damping")
    )
    if str(sequence.targets.columns[0]).endswith("/torque_residual"):
        offset += solver_pd(
            feature("position_error"),
            dq,
            parameters("joint_target_ke"),
            parameters("joint_target_kd"),
        )
    inverse = np.linalg.inv(mass)
    targets = np.concatenate(
        (torque, q, dq, offset, inverse.reshape(len(q), -1)), axis=1
    )
    if not np.isfinite(targets).all():
        raise ValueError("Non-finite torque_position training targets.")
    return targets


class TorquePositionLoss(nn.Module):
    """Torque Huber loss plus physical position MSE over sliding forecasts."""

    weights: Tensor
    mean: Tensor
    std: Tensor

    def __init__(
        self, config: TorquePositionLossConfig, dt: float, outputs: FeatureNormalization
    ) -> None:
        super().__init__()
        self.huber = nn.HuberLoss(delta=float(config.delta))
        self.weight = float(config.position_weight)
        self.horizon = float(config.horizon_s)
        self.steps = round(self.horizon / dt)
        # Trapezoidal quadrature of (horizon - t) * torque(t). The final
        # sample has weight zero. Keep constants resident for CUDA graphs.
        weights = torch.arange(self.steps, 0, -1, dtype=torch.float32) * dt**2
        weights[0] *= 0.5
        self.register_buffer("weights", weights)
        self.register_buffer("mean", torch.tensor(outputs.mean, dtype=torch.float32))
        self.register_buffer(
            "std", torch.tensor(outputs.standard_deviation, dtype=torch.float32)
        )

    def forward(self, predictions: Tensor, targets: Tensor) -> Tensor:
        joints = predictions.shape[-1]
        torque, q, dq, offset, inverse = targets.split(
            [joints, joints, joints, joints, joints * joints], dim=-1
        )
        effort = predictions * self.std + self.mean + offset
        # Each start has its own measured q, dq and frozen midpoint inertia.
        # Windows never cross a sequence boundary or use a future model input.
        n = self.steps
        windows = effort[:, :-1].unfold(1, n, 1)
        impulse = (windows * self.weights).sum(dim=-1)
        mid = n // 2
        inertia_inverse = inverse[:, mid : mid + impulse.shape[1]].unflatten(
            -1, (joints, joints)
        )
        displacement = (inertia_inverse @ impulse.unsqueeze(-1)).squeeze(-1)
        forecast = q[:, :-n] + self.horizon * dq[:, :-n] + displacement
        position_mse = (forecast - q[:, n:]).square().mean()
        return self.huber(predictions, torque) + self.weight * position_mse
