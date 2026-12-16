# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import newton
import numpy as np
import pytest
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


@pytest.mark.parametrize("damping", [(0.0, 0.0), (3.0, 7.0)])
def test_reused_bias_matches_public_inverse_dynamics_at_moving_states(damping):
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
    assert model.joint_damping is not None
    model.joint_damping.assign(damping)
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
            gravity.numpy() + coriolis.numpy() + np.asarray(damping) * qd,
            rtol=1e-5,
            atol=1e-6,
        )
        np.testing.assert_array_equal(state.body_q.numpy(), before_body_q)


def _sliding_model(damping, *, worlds=1):
    """Unit masses on collinear slides give an independently known mass matrix."""
    template = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    joints = []
    parent = -1
    for value in damping:
        body = template.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * 0.1))
        joints.append(
            template.add_joint_prismatic(
                parent=parent,
                child=body,
                axis=(1.0, 0.0, 0.0),
                damping=value,
                target_ke=0.0,
                target_kd=0.0,
                limit_lower=-10.0,
                limit_upper=10.0,
            )
        )
        parent = body
    template.add_articulation(joints)
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    builder.replicate(template, copy_count=worlds)
    return builder.finalize(device="cpu")


@pytest.mark.parametrize("dof_count", [1, 2])
@pytest.mark.parametrize("passive_damping", [0.0, 20.0])
@pytest.mark.parametrize("saturated", [False, True])
def test_external_pd_matches_linear_implicit_damped_physics(
    dof_count, passive_damping, saturated
):
    """The returned effort must satisfy PD at the actual implicitfast next state."""
    dt = 0.05
    damping = np.asarray([passive_damping, passive_damping / 2.0][:dof_count])
    model = _sliding_model(damping)
    state, next_state, control = model.state(), model.state(), model.control()
    q = np.asarray([0.1, -0.2][:dof_count])
    velocity = np.asarray([2.0, -1.0][:dof_count])
    target = np.asarray([0.7, 0.3][:dof_count])
    kp = np.asarray([100.0, 70.0][:dof_count])
    kd = np.asarray([4.0, 3.0][:dof_count])
    limits = np.full(dof_count, 1000.0)
    if saturated:
        limits[0] = 35.0 if passive_damping else 20.0
    indices = np.arange(dof_count).reshape(1, dof_count)
    actuation = ExternalImplicitPD(
        model,
        joint_names=[str(i) for i in range(dof_count)],
        q_indices=indices,
        dof_indices=indices,
        target_indices=indices,
        effort_limits=limits.tolist(),
    )
    actuation.apply_population(
        [{str(i): {"stiffness": kp[i], "damping": kd[i]} for i in range(dof_count)}]
    )
    assert state.joint_q is not None and state.joint_qd is not None
    assert control.joint_target_q is not None and control.joint_f is not None
    state.joint_q.assign(q)
    state.joint_qd.assign(velocity)
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    control.joint_target_q.assign(target)
    solver = newton.solvers.SolverMuJoCo(
        model,
        integrator="implicitfast",
        solver="newton",
        iterations=100,
        ls_iterations=20,
        disable_contacts=True,
    )

    # Independent momentum equation: (M + h*D)*v_next = M*v + h*tau.
    # Substitute the PD law only on the free DOFs; the first saturated DOF
    # instead supplies a constant effort to the coupled momentum equation.
    mass = (
        np.asarray([[1.0]]) if dof_count == 1 else np.asarray([[2.0, 1.0], [1.0, 1.0]])
    )
    drive_force = kp * (target - q)
    velocity_gain = kd + dt * kp
    free_gain = velocity_gain.copy()
    rhs_effort = drive_force.copy()
    if saturated:
        free_gain[0] = 0.0
        rhs_effort[0] = limits[0]
    expected_velocity = np.linalg.solve(
        mass + dt * np.diag(damping + free_gain),
        mass @ velocity + dt * rhs_effort,
    )
    raw_effort = drive_force - velocity_gain * expected_velocity
    if saturated:
        assert raw_effort[0] > limits[0]
    expected_effort = np.clip(raw_effort, -limits, limits)

    actuation.before_substep(state, control, dt)
    np.testing.assert_allclose(
        control.joint_f.numpy(), expected_effort, rtol=2e-5, atol=1e-5
    )
    solver.step(state, next_state, control, None, dt)
    assert next_state.joint_q is not None and next_state.joint_qd is not None
    np.testing.assert_allclose(
        next_state.joint_qd.numpy(), expected_velocity, rtol=2e-5
    )
    np.testing.assert_allclose(
        next_state.joint_q.numpy(), q + dt * expected_velocity, rtol=2e-5
    )
    np.testing.assert_allclose(
        control.joint_f.numpy(),
        np.clip(
            kp * (target - next_state.joint_q.numpy())
            - kd * next_state.joint_qd.numpy(),
            -limits,
            limits,
        ),
        rtol=2e-5,
        atol=1e-5,
    )


@pytest.fixture
def friction_slider():
    model = _sliding_model([10.0])
    assert model.joint_friction is not None
    model.joint_friction.fill_(2.0)
    indices = np.asarray([[0]])
    actuation = ExternalImplicitPD(
        model,
        joint_names=["slide"],
        q_indices=indices,
        dof_indices=indices,
        target_indices=indices,
        effort_limits=[1000.0],
    )
    return model, actuation


@pytest.mark.parametrize("velocity", [-2.0, 2.0])
def test_external_pd_recovers_sliding_friction_at_the_physical_next_state(
    friction_slider, velocity
):
    model, actuation = friction_slider
    actuation.apply_population([{"slide": {"stiffness": 100.0, "damping": 4.0}}])
    state, next_state, control = model.state(), model.state(), model.control()
    assert state.joint_q is not None and state.joint_qd is not None
    assert control.joint_f is not None and control.joint_target_q is not None
    state.joint_qd.fill_(velocity)
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    control.joint_target_q.fill_(0.2)
    solver = newton.solvers.SolverMuJoCo(
        model, integrator="implicitfast", disable_contacts=True
    )
    dt = 0.01
    actuation.before_substep(state, control, dt)
    solver.step(state, next_state, control, None, dt)
    assert next_state.joint_qd is not None and next_state.joint_q is not None
    speed = float(next_state.joint_qd.numpy()[0])
    assert velocity * speed > 0
    # Infer friction from unit-mass momentum and the end-of-step PD law.
    effort = 100.0 * (0.2 - float(next_state.joint_q.numpy()[0])) - 4.0 * speed
    friction = effort - 10.0 * speed - (speed - velocity) / dt
    assert friction == pytest.approx(np.copysign(2.0, velocity), abs=5e-5)
    np.testing.assert_allclose(control.joint_f.numpy(), [effort], atol=1e-5)


def test_external_pd_friction_cannot_reverse_an_isolated_sliding_joint(friction_slider):
    model, actuation = friction_slider
    actuation.apply_population([{"slide": {"stiffness": 0.0, "damping": 4.0}}])
    state, control = model.state(), model.control()
    assert state.joint_qd is not None and control.joint_f is not None
    for velocity in (0.01, 0.0, -0.01):
        state.joint_qd.fill_(velocity)
        control.joint_f.zero_()
        actuation.before_substep(state, control, 0.01)
        # The available friction impulse exceeds the initial momentum.
        # The predicted stop requires no additional derivative effort.
        np.testing.assert_allclose(control.joint_f.numpy(), [0.0], atol=1e-6)


def test_external_pd_refreshes_each_world_passive_parameters_without_mutating_physics():
    model = _sliding_model([0.0], worlds=2)
    indices = np.asarray([[0], [1]])
    actuation = ExternalImplicitPD(
        model,
        joint_names=["slide"],
        q_indices=indices,
        dof_indices=indices,
        target_indices=indices,
        effort_limits=[1000.0],
    )
    actuation.apply_population(
        [
            {"slide": {"stiffness": 100.0, "damping": 4.0}},
            {"slide": {"stiffness": 70.0, "damping": 3.0}},
        ]
    )
    state, control = model.state(), model.control()
    assert state.joint_q is not None and state.joint_qd is not None
    assert control.joint_target_q is not None and control.joint_f is not None
    q, velocity, target = (
        np.asarray([0.1, -0.2]),
        np.asarray([2.0, -2.0]),
        np.asarray([0.7, 0.3]),
    )
    kp, kd = np.asarray([100.0, 70.0]), np.asarray([4.0, 3.0])
    state.joint_q.assign(q)
    state.joint_qd.assign(velocity)
    control.joint_target_q.assign(target)
    physical_armature = model.joint_armature
    physical_damping = model.joint_damping
    assert physical_armature is not None and physical_damping is not None
    assert model.joint_friction is not None
    for dt, armature, damping, friction in (
        (0.05, [0.2, 0.4], [20.0, 5.0], [1.0, 2.0]),
        (0.02, [0.6, 0.0], [4.0, 30.0], [0.0, 120.0]),
        (0.05, [0.2, 0.4], [20.0, 5.0], [1.0, 2.0]),
    ):
        physical_armature.assign(armature)
        physical_damping.assign(damping)
        model.joint_friction.assign(friction)
        control.joint_f.zero_()
        mass = 1.0 + np.asarray(armature)
        drag = np.minimum(friction, mass * np.abs(velocity) / dt) * np.sign(velocity)
        expected_velocity = (mass * velocity + dt * (kp * (target - q) - drag)) / (
            mass + dt * (np.asarray(damping) + kd) + dt**2 * kp
        )
        expected_effort = (
            kp * (target - q - dt * expected_velocity) - kd * expected_velocity
        )
        actuation.before_substep(state, control, dt)
        np.testing.assert_allclose(control.joint_f.numpy(), expected_effort, rtol=2e-5)
        assert model.joint_armature is physical_armature
        assert model.joint_damping is physical_damping
        np.testing.assert_allclose(physical_armature.numpy(), armature)
        np.testing.assert_allclose(physical_damping.numpy(), damping)
        np.testing.assert_allclose(model.joint_friction.numpy(), friction)


@pytest.mark.parametrize("friction", [0.0, 2.0])
def test_external_pd_includes_passive_forces_on_uncontrolled_coupled_dofs(friction):
    model = _sliding_model([20.0, 10.0])
    assert model.joint_friction is not None
    model.joint_friction.assign([friction, 0.0])
    indices = np.asarray([[1]])
    actuation = ExternalImplicitPD(
        model,
        joint_names=["slide_b"],
        q_indices=indices,
        dof_indices=indices,
        target_indices=indices,
        effort_limits=[1000.0],
    )
    actuation.apply_population([{"slide_b": {"stiffness": 70.0, "damping": 3.0}}])
    state, control = model.state(), model.control()
    assert state.joint_q is not None and state.joint_qd is not None
    assert control.joint_target_q is not None and control.joint_f is not None
    state.joint_q.assign([0.1, -0.2])
    state.joint_qd.assign([2.0, -1.0])
    control.joint_target_q.assign([0.7, 0.3])
    dt = 0.05
    mass = np.asarray([[2.0, 1.0], [1.0, 1.0]])
    expected_velocity = np.linalg.solve(
        mass + dt * np.diag([20.0, 10.0 + 3.0 + dt * 70.0]),
        mass @ np.asarray([2.0, -1.0]) + dt * np.asarray([-friction, 70.0 * 0.5]),
    )
    expected_effort = (
        70.0 * (0.5 - dt * expected_velocity[1]) - 3.0 * expected_velocity[1]
    )
    actuation.before_substep(state, control, dt)
    np.testing.assert_allclose(
        control.joint_f.numpy(), [0.0, expected_effort], rtol=2e-5
    )
