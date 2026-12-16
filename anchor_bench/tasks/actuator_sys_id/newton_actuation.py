# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""How candidate PD gains reach a Newton simulation during sysID."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from copy import copy
from typing import ClassVar, cast

import newton
import numpy as np
import warp as wp
from newton._src.sim.inverse_dynamics import (
    _compute_coriolis_force,
    _compute_gravity_force,
    _InverseDynamicsScratchBuffer,
)
from newton.actuators import Actuator, ClampingMaxEffort, DrivePD, JointSpaceResponse

from anchor_bench.tasks.actuator_sys_id.model import Candidate


class NewtonActuation(ABC):
    """Apply candidate PD gains for a subset of joints across all worlds."""

    @abstractmethod
    def apply_population(self, population: Sequence[Candidate]) -> None:
        """Write each world's candidate stiffness and damping."""

    def before_substep(
        self, state: newton.State, control: newton.Control | None, dt: float
    ) -> None:
        """Update actuator efforts before a physics substep."""

    def reset(self, control: newton.Control) -> None:
        """Clear per-episode actuator state when a trajectory restarts."""

    def is_graphable(self) -> bool:
        """Return whether before_substep can run inside a captured graph."""
        return True


class NativePD(NewtonActuation):
    """Fit gains through the solver's own joint position drive."""

    _ARRAYS: ClassVar[tuple[tuple[str, str], ...]] = (
        ("stiffness", "joint_target_ke"),
        ("damping", "joint_target_kd"),
    )

    def __init__(
        self,
        model: newton.Model,
        *,
        joint_names: Sequence[str],
        dof_indices: np.ndarray,
    ) -> None:
        self._model = model
        self._joint_names = tuple(joint_names)
        self._dof_indices = dof_indices
        self._base = {
            array_name: np.array(getattr(model, array_name).numpy(), copy=True)
            for _, array_name in self._ARRAYS
        }

    def apply_population(self, population: Sequence[Candidate]) -> None:
        for parameter, array_name in self._ARRAYS:
            values = np.array(self._base[array_name], copy=True)
            for world, candidate in enumerate(population):
                for column, joint in enumerate(self._joint_names):
                    values[self._dof_indices[world, column]] = candidate[joint][
                        parameter
                    ]
            getattr(self._model, array_name).assign(values)


@wp.kernel
# Warp's array subscription is its public kernel annotation syntax.
def _update_response_armature(
    armature: wp.array(dtype=float),  # pyright: ignore[reportInvalidTypeForm]
    damping: wp.array(dtype=float),  # pyright: ignore[reportInvalidTypeForm]
    dt: float,
    effective_armature: wp.array(dtype=float),  # pyright: ignore[reportInvalidTypeForm]
):
    index = wp.tid()
    effective_armature[index] = armature[index] + dt * damping[index]


@wp.kernel
def _sum_bias(
    gravity: wp.array(dtype=float),  # pyright: ignore[reportInvalidTypeForm]
    coriolis: wp.array(dtype=float),  # pyright: ignore[reportInvalidTypeForm]
    damping: wp.array(dtype=float),  # pyright: ignore[reportInvalidTypeForm]
    velocity: wp.array(dtype=float),  # pyright: ignore[reportInvalidTypeForm]
    friction: wp.array(dtype=float),  # pyright: ignore[reportInvalidTypeForm]
    articulation: wp.array(dtype=wp.int32),  # pyright: ignore[reportInvalidTypeForm]
    local_dof: wp.array(dtype=wp.int32),  # pyright: ignore[reportInvalidTypeForm]
    response: wp.array(dtype=float, ndim=3),  # pyright: ignore[reportInvalidTypeForm]
    dt: float,
    bias: wp.array(dtype=float),  # pyright: ignore[reportInvalidTypeForm]
):
    index = wp.tid()
    speed = velocity[index]
    drag = damping[index] * speed
    # Standalone joints have no response block (articulation = -1).
    if friction[index] > 0.0 and articulation[index] >= 0:
        # Freeze sliding direction for this substep. Cap the impulse at a
        # stop on this axis, accounting for the damping already in drag.
        axis = local_dof[index]
        mobility = response[articulation[index], axis, axis]
        if mobility > 0.0:
            stop = wp.max(0.0, 1.0 / (dt * mobility) - damping[index]) * speed
            drag += wp.clamp(stop, -friction[index], friction[index])
    bias[index] = gravity[index] + coriolis[index] + drag


class ExternalImplicitPD(NewtonActuation):
    """Newton's implicit PD actuator with effort clamping and bias feedback.

    The PD law is solved against the coupled joint-space response, with the
    gravity, Coriolis, damping and sliding friction at the current state, before
    every physics substep. The response includes inertia, armature and the
    implicit linear joint damping term. Stiction, limits and other native
    drive forces remain active in physics but are absent from the prediction.
    Velocity limits are not applied.
    """

    def __init__(
        self,
        model: newton.Model,
        *,
        joint_names: Sequence[str],
        q_indices: np.ndarray,
        dof_indices: np.ndarray,
        target_indices: np.ndarray,
        effort_limits: Sequence[float],
    ) -> None:
        device = model.device
        count = dof_indices.size
        world_count = dof_indices.shape[0]
        drive = DrivePD(
            kp=wp.zeros(count, dtype=float, device=device),
            kd=wp.zeros(count, dtype=float, device=device),
        )
        clamp = ClampingMaxEffort(
            max_effort=wp.array(
                np.tile(np.asarray(effort_limits, dtype=np.float32), world_count),
                dtype=float,
                device=device,
            )
        )
        # For linear passive damping D, the predicted velocity increment is
        # h*(M+h*D)^-1*(tau-b-D*v). A shallow model copy lets Newton assemble
        # that response through its armature term without modifying the model
        # used by the physics solver. All other model arrays remain shared.
        assert model.joint_armature is not None
        predictor = copy(model)
        predictor.joint_armature = wp.empty_like(model.joint_armature)
        response = JointSpaceResponse(predictor)
        actuator = Actuator(
            indices=wp.array(dof_indices.ravel(), dtype=wp.uint32, device=device),
            drive=drive,
            clamping=[clamp],
            pos_indices=wp.array(q_indices.ravel(), dtype=wp.uint32, device=device),
            target_pos_indices=wp.array(
                target_indices.ravel(), dtype=wp.uint32, device=device
            ),
            control_feedforward_attr=None,
        )
        actuator.set_effort_mode_implicit(response)
        self._model = model
        self._joint_names = tuple(joint_names)
        self._response = response
        self._actuator = actuator
        # Binding replaces the constructor arrays with live views; keep those.
        self._kp = drive.kp
        self._kd = drive.kd
        # Newton 1e5036c exposes no public scratch-reuse API. Keep this adapter
        # aligned with its passive-ID implementation when updating the pin.
        assert model.joint_target_q is not None
        self._bias_scratch = _InverseDynamicsScratchBuffer(
            body_count=model.body_count,
            articulation_count=model.articulation_count,
            joint_dof_count=model.joint_dof_count,
            joint_target_q_count=model.joint_target_q.shape[0],
            max_dofs_per_articulation=model.max_dofs_per_articulation,
            max_joints_per_articulation=model.max_joints_per_articulation,
            world_count=model.world_count,
            device=device,
        )
        self._gravity = wp.zeros(model.joint_dof_count, dtype=float, device=device)
        self._coriolis = wp.zeros_like(self._gravity)
        self._bias = wp.zeros_like(self._gravity)

    def apply_population(self, population: Sequence[Candidate]) -> None:
        for parameter, target in (("stiffness", self._kp), ("damping", self._kd)):
            target.assign(
                np.asarray(
                    [
                        candidate[joint][parameter]
                        for candidate in population
                        for joint in self._joint_names
                    ],
                    dtype=np.float32,
                )
            )

    def before_substep(
        self, state: newton.State, control: newton.Control | None, dt: float
    ) -> None:
        wp.launch(
            _update_response_armature,
            dim=self._model.joint_dof_count,
            inputs=[self._model.joint_armature, self._model.joint_damping, dt],
            outputs=[self._response.model.joint_armature],
            device=self._model.device,
        )
        self._response.refresh(state)
        # refresh already updates this private FK state without changing the
        # solver-owned poses. Reuse it and the persistent RNEA buffers.
        bias_state = self._response._fk_state
        _compute_gravity_force(
            self._model, bias_state, self._gravity, self._bias_scratch
        )
        _compute_coriolis_force(
            self._model, bias_state, self._coriolis, self._bias_scratch
        )
        wp.launch(
            _sum_bias,
            dim=self._model.joint_dof_count,
            inputs=[
                self._gravity,
                self._coriolis,
                self._model.joint_damping,
                state.joint_qd,
                self._model.joint_friction,
                self._response._dof_articulation,
                self._response._dof_local_index,
                self._response.inverse_blocks,
                dt,
                self._bias,
            ],
            device=self._model.device,
        )
        # The stepper always provides a control with joint efforts.
        self._actuator.step(
            state, cast("newton.Control", control), dt=dt, bias_force=self._bias
        )

    def reset(self, control: newton.Control) -> None:
        if control.joint_f is not None:
            control.joint_f.zero_()

    def is_graphable(self) -> bool:
        # Newton actuator internals may still allocate while capturing. Keep
        # eager stepping available when Warp cannot capture those allocations.
        return (
            wp.is_mempool_enabled(self._model.device) and self._actuator.is_graphable()
        )
