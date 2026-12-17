# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import newton
import numpy as np
import warp as wp

from anchor_bench.tasks.actuator_sys_id.newton_actuation import (
    ExternalImplicitPD,
    NativePD,
)


class FakeArray:
    def __init__(self, values):
        self.values = np.asarray(values, dtype=np.float32)

    def numpy(self):
        return self.values

    def assign(self, values):
        self.values = np.asarray(values, dtype=np.float32)


def test_native_pd_writes_each_world_gains_and_keeps_other_dofs():
    model = SimpleNamespace(
        joint_target_ke=FakeArray([9.0, 0.0, 9.0, 0.0]),
        joint_target_kd=FakeArray([8.0, 0.0, 8.0, 0.0]),
    )
    actuation = NativePD(
        cast(Any, model), joint_names=["hip"], dof_indices=np.asarray([[1], [3]])
    )

    actuation.apply_population(
        [
            {"hip": {"stiffness": 10.0, "damping": 1.0}},
            {"hip": {"stiffness": 20.0, "damping": 2.0}},
        ]
    )

    np.testing.assert_allclose(model.joint_target_ke.values, [9.0, 10.0, 9.0, 20.0])
    np.testing.assert_allclose(model.joint_target_kd.values, [8.0, 1.0, 8.0, 2.0])
    assert actuation.is_graphable()


def _pendulum_model(worlds: int = 2) -> newton.Model:
    template = newton.ModelBuilder()
    link = template.add_link(
        mass=1.0, com=(0.0, 0.0, -0.5), inertia=wp.mat33(np.eye(3) * 0.1)
    )
    joint = template.add_joint_revolute(parent=-1, child=link, axis=(0.0, 1.0, 0.0))
    template.add_articulation([joint])
    builder = newton.ModelBuilder()
    builder.replicate(template, copy_count=worlds)
    return builder.finalize(device="cpu")


def test_external_pd_writes_candidate_gains_to_the_actuator():
    with wp.ScopedDevice("cpu"):
        model = _pendulum_model()
        indices = np.asarray([[0], [1]])
        actuation = ExternalImplicitPD(
            model,
            joint_names=["hinge"],
            q_indices=indices,
            dof_indices=indices,
            target_indices=indices,
            effort_limits=[5.0],
        )
        actuation.apply_population(
            [
                {"hinge": {"stiffness": 10.0, "damping": 1.0}},
                {"hinge": {"stiffness": 20.0, "damping": 2.0}},
            ]
        )
        np.testing.assert_allclose(actuation._kp.numpy(), [10.0, 20.0])
        np.testing.assert_allclose(actuation._kd.numpy(), [1.0, 2.0])


def test_external_pd_reset_clears_joint_effort_and_substep_writes_it():
    with wp.ScopedDevice("cpu"):
        model = _pendulum_model()
        indices = np.asarray([[0], [1]])
        actuation = ExternalImplicitPD(
            model,
            joint_names=["hinge"],
            q_indices=indices,
            dof_indices=indices,
            target_indices=indices,
            effort_limits=[5.0],
        )
        actuation.apply_population([{"hinge": {"stiffness": 50.0, "damping": 1.0}}] * 2)
        state, control = model.state(), model.control()
        assert control.joint_target_q is not None
        control.joint_target_q.assign(np.asarray([0.5, 0.5], dtype=np.float32))
        actuation.before_substep(state, control, 0.01)
        assert control.joint_f is not None
        effort = control.joint_f.numpy()
        assert np.all(np.abs(effort) > 0.0)
        assert np.all(np.abs(effort) <= 5.0 + 1e-5)  # clamped inside the solve

        actuation.reset(control)
        np.testing.assert_array_equal(control.joint_f.numpy(), [0.0, 0.0])


def test_gravity_loaded_pendulum_bias_and_reused_scratch(monkeypatch):
    """At zero tracking error, implicit PD opposes gravity by its predicted response."""
    import newton._src.actuators.joint_space_response as response_module
    from newton._src.sim import inverse_dynamics

    model = _pendulum_model(worlds=1)
    indices = np.asarray([[0]])
    actuation = ExternalImplicitPD(
        model,
        joint_names=["hinge"],
        q_indices=indices,
        dof_indices=indices,
        target_indices=indices,
        effort_limits=[100.0],
    )
    kp, kd, dt = 50.0, 2.0, 0.01
    actuation.apply_population([{"hinge": {"stiffness": kp, "damping": kd}}])
    state, control = model.state(), model.control()
    assert state.joint_q is not None
    assert control.joint_target_q is not None
    assert control.joint_f is not None
    fk_calls = []
    original_fk = newton.eval_fk

    def count_fk(*args, **kwargs):
        fk_calls.append(True)
        return original_fk(*args, **kwargs)

    monkeypatch.setattr(response_module, "eval_fk", count_fk)
    monkeypatch.setattr(newton, "eval_fk", count_fk)
    original_scratch = inverse_dynamics._InverseDynamicsScratchBuffer
    allocations = []

    def count_scratch(*args, **kwargs):
        allocations.append(True)
        return original_scratch(*args, **kwargs)

    monkeypatch.setattr(
        inverse_dynamics, "_InverseDynamicsScratchBuffer", count_scratch
    )
    for q in (0.6, -0.4, 0.6):
        state.joint_q.assign([q])
        control.joint_target_q.assign([q])
        control.joint_f.zero_()
        actuation.before_substep(state, control, dt)
        # M = I_yy + m*l^2; g(q) = m*g*l*sin(q), with zero velocity.
        mass = 0.1 + 0.5**2
        gravity = 9.81 * 0.5 * np.sin(q)
        expected = (dt * kd + dt**2 * kp) * gravity / (mass + dt * kd + dt**2 * kp)
        np.testing.assert_allclose(actuation._bias.numpy(), [gravity], rtol=1e-5)
        np.testing.assert_allclose(control.joint_f.numpy(), [expected], rtol=2e-4)
        assert control.joint_f.numpy()[0] * gravity > 0
    assert not allocations, "passive-bias scratch must be allocated before stepping"
    assert len(fk_calls) == 3, "response and passive bias must share one FK per step"


def test_external_pd_without_mempool_declines_graph_capture(monkeypatch):
    model = _pendulum_model(worlds=1)
    indices = np.asarray([[0]])
    actuation = ExternalImplicitPD(
        model,
        joint_names=["hinge"],
        q_indices=indices,
        dof_indices=indices,
        target_indices=indices,
        effort_limits=[5.0],
    )
    monkeypatch.setattr(wp, "is_mempool_enabled", lambda device: False)
    monkeypatch.setattr(actuation._actuator, "is_graphable", lambda: True)
    assert not actuation.is_graphable()


def test_reused_bias_matches_public_inverse_dynamics_at_moving_states():
    builder = newton.ModelBuilder()
    links = [
        builder.add_link(
            mass=1.0, com=(0.0, 0.0, -0.5), inertia=wp.mat33(np.eye(3) * 0.1)
        )
        for _ in range(2)
    ]
    joints = [
        builder.add_joint_revolute(parent=-1, child=links[0], axis=(0.0, 1.0, 0.0)),
        builder.add_joint_revolute(
            parent=links[0],
            child=links[1],
            axis=(0.0, 1.0, 0.0),
            parent_xform=wp.transform((0.0, 0.0, -1.0), wp.quat_identity()),
        ),
    ]
    builder.add_articulation(joints)
    model = builder.finalize(device="cpu")
    indices = np.asarray([[0, 1]])
    actuation = ExternalImplicitPD(
        model,
        joint_names=["a", "b"],
        q_indices=indices,
        dof_indices=indices,
        target_indices=indices,
        effort_limits=[100.0, 100.0],
    )
    state, control = model.state(), model.control()
    # Physical loss parameters belong to the solver. The controller should
    # use Newton's own response and gravity/Coriolis bias without corrections.
    assert model.joint_damping is not None and model.joint_friction is not None
    model.joint_damping.assign([3.0, 7.0])
    model.joint_friction.assign([1.0, 2.0])
    response = newton.actuators.JointSpaceResponse(model)
    reference = model.state()
    gravity = wp.zeros(2, dtype=float, device="cpu")
    coriolis = wp.zeros_like(gravity)
    assert state.joint_q is not None and state.joint_qd is not None
    assert reference.joint_q is not None and reference.joint_qd is not None
    assert state.body_q is not None
    for q, qd in (
        ([0.6, -0.4], [1.5, -2.0]),
        ([-0.2, 0.8], [-0.5, 3.0]),
        ([0.6, -0.4], [1.5, -2.0]),
    ):
        state.joint_q.assign(q)
        state.joint_qd.assign(qd)
        reference.joint_q.assign(q)
        reference.joint_qd.assign(qd)
        newton.eval_fk(model, reference.joint_q, reference.joint_qd, reference)
        newton.eval_inverse_dynamics_passive(
            model, reference, gravity_force=gravity, coriolis_force=coriolis
        )
        assert np.linalg.norm(coriolis.numpy()) > 0.1
        before_body_q = state.body_q.numpy().copy()
        actuation.before_substep(state, control, 0.01)
        np.testing.assert_allclose(
            actuation._bias.numpy(),
            gravity.numpy() + coriolis.numpy(),
            rtol=1e-5,
            atol=1e-6,
        )
        response.refresh(reference)
        np.testing.assert_allclose(
            np.asarray(actuation._response.inverse_blocks),
            np.asarray(response.inverse_blocks),
        )
        np.testing.assert_array_equal(state.body_q.numpy(), before_body_q)
