# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any, cast

import newton
import numpy as np
import pytest
import warp as wp

from anchor_bench.core.simulation.newton import NewtonSimulationContext
from anchor_bench.schema.actuator_sys_id import ActuatorSysIdConfig, Bound
from anchor_bench.tasks.actuator_sys_id import simulation as simulation_module
from anchor_bench.tasks.actuator_sys_id import usd as usd_module
from anchor_bench.tasks.actuator_sys_id.model import Candidate, Trajectory
from anchor_bench.tasks.actuator_sys_id.newton_actuation import NativePD
from anchor_bench.tasks.actuator_sys_id.parameter_space import create_parameter_space
from anchor_bench.tasks.actuator_sys_id.simulation import (
    NewtonPopulationEvaluator,
    _accumulate_position_error,
    _advance_step,
    _builder_joint_indices,
    _model_joint_indices,
    _write_targets,
)


def _config(tmp_path, *, dataset_dt=0.005):
    return ActuatorSysIdConfig.model_validate(
        {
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
                "resampling": {"type": "uniform", "dt": dataset_dt},
            },
        }
    )


def test_newton_joint_mapping_separates_state_and_target_layouts():
    class FakeArray:
        def __init__(self, values):
            self.values = np.asarray(values)

        def numpy(self):
            return self.values

    model = cast(
        "newton.Model",
        SimpleNamespace(
            joint_label=["root", "hip", "root", "hip"],
            joint_world=FakeArray([0, 0, 1, 1]),
            joint_q_start=FakeArray([0, 7, 8, 15, 16]),
            joint_qd_start=FakeArray([0, 6, 7, 13, 14]),
            joint_target_q_start=FakeArray([0, 5, 6, 11, 12]),
        ),
    )

    q_indices, dof_indices, target_indices = _model_joint_indices(
        model,
        ["hip"],
        2,
    )

    np.testing.assert_array_equal(q_indices, [[7], [15]])
    np.testing.assert_array_equal(dof_indices, [[6], [13]])
    np.testing.assert_array_equal(target_indices, [[5], [11]])


def test_newton_joint_mapping_rejects_non_scalar_targets():
    class FakeArray:
        def __init__(self, values):
            self.values = np.asarray(values)

        def numpy(self):
            return self.values

    model = cast(
        "newton.Model",
        SimpleNamespace(
            joint_label=["root", "hip", "root", "hip"],
            joint_world=FakeArray([0, 0, 1, 1]),
            joint_q_start=FakeArray([0, 7, 8, 15, 16]),
            joint_qd_start=FakeArray([0, 6, 7, 13, 14]),
            joint_target_q_start=FakeArray([0, 5, 7, 12, 14]),
        ),
    )

    with pytest.raises(ValueError, match="joint 'hip' is not scalar"):
        _model_joint_indices(model, ["hip"], 2)


def test_builder_joint_mapping_handles_final_joint_without_end_sentinel():
    builder = cast(
        "newton.ModelBuilder",
        SimpleNamespace(
            joint_label=["root", "hip"],
            joint_q_start=[0, 0],
            joint_qd_start=[0, 0],
            joint_coord_count=1,
            joint_dof_count=1,
        ),
    )

    assert _builder_joint_indices(builder, ["hip"]) == {"hip": (0, 0)}


@pytest.mark.parametrize("solve", ["block_sparse_joints", "block_sparse_levels"])
@pytest.mark.parametrize(
    ("joint_type", "articulated"),
    [("prismatic", True), ("prismatic", False), ("revolute", False)],
)
@pytest.mark.parametrize(
    "armature_bounds",
    [
        {"lower": 0.0, "upper": 0.1, "initial": 0.0},
        {"lower": 0.1, "upper": 0.1},
    ],
    ids=["initial-zero", "pinned-nonzero"],
)
def test_sparse_vbd_rejects_unsupported_armature_bounds(
    tmp_path, solve, joint_type, articulated, armature_bounds
):
    # Checking only the initial candidate misses an ineffective fitted parameter.
    config = _config(tmp_path)
    config.simulation.solver.type = "vbd"
    config.simulation.solver.settings = {"rigid_articulation_solve": solve}
    config.joint_parameters[0].parameters.armature = Bound.model_validate(
        armature_bounds
    )
    builder = _scalar_template(joint_type, articulated)
    evaluator = _template_evaluator(config)

    with pytest.raises(
        ValueError,
        match=r"joint_parameters\[0\]\.parameters\.armature.*hip.*revolute.*articulation",
    ):
        evaluator._configure_template(
            builder,
            _builder_joint_indices(builder, ["hip"]),
            evaluator.parameter_space.decode(
                evaluator.parameter_space.initial_normalized
            ),
        )


@pytest.mark.parametrize("solve", ["block_sparse_joints", "block_sparse_levels"])
@pytest.mark.parametrize(
    ("joint_type", "articulated", "armature"),
    [
        ("revolute", True, 0.1),
        ("revolute", True, 0.0),
        ("revolute", False, 0.0),
        ("prismatic", True, 0.0),
        ("prismatic", False, 0.0),
    ],
)
def test_sparse_vbd_preserves_supported_or_zero_armature(
    tmp_path, solve, joint_type, articulated, armature
):
    config = _config(tmp_path)
    config.simulation.solver.type = "vbd"
    config.simulation.solver.settings = {"rigid_articulation_solve": solve}
    bounds = config.joint_parameters[0].parameters.armature
    bounds.lower = bounds.upper = armature
    builder = _scalar_template(joint_type, articulated)
    evaluator = _template_evaluator(config)

    evaluator._configure_template(
        builder,
        _builder_joint_indices(builder, ["hip"]),
        evaluator.parameter_space.decode(evaluator.parameter_space.initial_normalized),
    )

    assert builder.joint_armature == [armature]
    assert builder.joint_target_ke == [15.0]


def _scalar_template(joint_type, articulated):
    builder = newton.ModelBuilder()
    body = builder.add_link(mass=1.0)
    add_joint = (
        builder.add_joint_revolute
        if joint_type == "revolute"
        else builder.add_joint_prismatic
    )
    joint = add_joint(-1, body, label="/robot/hip")
    if articulated:
        builder.add_articulation([joint])
    return builder


def _template_evaluator(config):
    evaluator = NewtonPopulationEvaluator.__new__(NewtonPopulationEvaluator)
    evaluator.config = config
    evaluator.joint_names = ["hip"]
    evaluator._group_by_joint = {"hip": config.joint_parameters[0]}
    evaluator.parameter_space = create_parameter_space(config)
    return evaluator


def test_actuator_config_rejects_dataset_timestep_mismatch(tmp_path):
    with pytest.raises(ValueError, match="resampling dt must match"):
        _config(tmp_path, dataset_dt=0.01)


@pytest.mark.parametrize("batch_size", [None, 99])
def test_newton_evaluator_uses_shared_simulation_context(
    batch_size,
    tmp_path,
    monkeypatch,
    caplog,
):
    class FakeArray:
        def __init__(self, values):
            self.values = np.asarray(values, dtype=np.float32)

        def numpy(self):
            return self.values

    class FakeContext:
        def __init__(self):
            self.created_world_count = None
            self.solver_type = "warp_mujoco"
            self.solver_settings = {}
            self.captured_step = None
            self.after_interval = None
            self.template = SimpleNamespace(
                joint_target_mode=[0],
                joint_target_ke=[0.0],
                joint_target_kd=[0.0],
                joint_armature=[0.0],
                joint_friction=[0.0],
                joint_damping=[0.0],
                joint_effort_limit=[0.0],
                joint_velocity_limit=[0.0],
            )
            self.control = SimpleNamespace(joint_target_q=FakeArray([8.0, 9.0]))
            self.model = SimpleNamespace(
                device="cpu",
                joint_q=FakeArray([0.0, 0.0]),
                joint_qd=FakeArray([0.0, 0.0]),
                joint_target_q=FakeArray([1.0, 2.0]),
                joint_target_ke=FakeArray([0.0, 0.0]),
                joint_target_kd=FakeArray([0.0, 0.0]),
                joint_armature=FakeArray([0.0, 0.0]),
                joint_friction=FakeArray([0.0, 0.0]),
                joint_damping=FakeArray([0.0, 0.0]),
            )
            self.solver = object()

        def initialize(
            self,
            *,
            world_count,
            configure_builder,
            configuration_key,
            solver_type,
            solver_settings,
        ):
            self.created_world_count = world_count
            self.configuration_key = configuration_key
            self.solver_type = solver_type
            self.solver_settings = solver_settings
            configure_builder(self.template)

        def set_before_substep(self, callback):
            self.before_substep = callback

        def set_after_interval(self, callback):
            self.after_interval = callback

        def capture_step_graph(self, *, dt, substeps):
            self.captured_step = (dt, substeps)
            return True

    context = FakeContext()
    config = _config(tmp_path).model_copy(update={"trajectory_batch_size": batch_size})
    monkeypatch.setattr(
        simulation_module,
        "_builder_joint_indices",
        lambda builder, joint_names: {"hip": (0, 0)},
    )
    monkeypatch.setattr(
        simulation_module,
        "_model_joint_indices",
        lambda model, joint_names, num_envs: (
            np.asarray([[0], [1]]),
            np.asarray([[0], [1]]),
            np.asarray([[0], [1]]),
        ),
    )

    with caplog.at_level(logging.DEBUG, logger=simulation_module.__name__):
        evaluator = NewtonPopulationEvaluator(
            config, create_parameter_space(config), cast(Any, context)
        )

    original_hook = context.after_interval
    with pytest.raises(RuntimeError, match="one.*evaluator"):
        NewtonPopulationEvaluator(
            config, create_parameter_space(config), cast(Any, context)
        )
    assert context.after_interval == original_hook

    assert evaluator._simulation_context is context
    assert evaluator._simulation_context.control is context.control

    assert not hasattr(context, "before_substep")
    np.testing.assert_allclose(evaluator._base_targets, [1.0, 2.0])
    assert context.created_world_count == config.num_envs
    assert context.template.joint_target_ke == [15.0]
    assert context.captured_step == (pytest.approx(0.005), 5)
    assert context.solver_type == "warp_mujoco"
    assert context.solver_settings == {
        "solver": "newton",
        "integrator": "implicitfast",
        "iterations": 10,
        "ls_iterations": 4,
    }
    assert evaluator.run_summary() == {
        "solver": {"type": "warp_mujoco", "settings": context.solver_settings}
    }
    assert context.after_interval == evaluator._after_interval
    assert (
        "Initialized device score accumulation device=cpu worlds=2 "
        "trajectory_slots=1 joints=1" in caplog.text
    )

    candidate: Candidate = {"hip": {"stiffness": 20.0}}

    def write_usd(
        source,
        output,
        parameters,
        controller_clamps,
        config_metadata,
        *,
        unlimited_velocity_joints,
    ):
        assert unlimited_velocity_joints == set()
        assert source == config.simulation.usd_path
        assert parameters == candidate
        assert controller_clamps == {
            "hip": config.joint_parameters[0].controller.clamps
        }
        assert config_metadata == config.model_dump_json()
        output.write_text("#usda 1.0\n", encoding="utf-8")

    monkeypatch.setattr(usd_module, "write_identified_usd_layer", write_usd)
    exported = evaluator.export_model(candidate, tmp_path)
    assert exported == tmp_path / "identified.usda"
    assert exported.is_file()


def test_newton_evaluator_weights_episode_mse_by_transition_count(monkeypatch):
    class FakeScoreArray:
        def __init__(self):
            self.values = np.zeros(4, dtype=np.float64)

        def zero_(self):
            self.values.fill(0.0)

        def numpy(self):
            return self.values

    evaluator = NewtonPopulationEvaluator.__new__(NewtonPopulationEvaluator)
    evaluator.num_envs = 2
    evaluator.trajectory_slots = 2
    evaluator.buffer_steps = 0
    evaluator.joint_names = ["hip"]
    evaluator._commands = cast(Any, SimpleNamespace(shape=(2, 10, 1)))
    evaluator._step_graph_pending = False
    evaluator._cached_trajectories = ()
    score_sums = FakeScoreArray()
    evaluator._score_sums = cast(Any, score_sums)

    def trajectory(name, samples):
        return Trajectory(
            experiment=name,
            joint_names=["hip"],
            commanded_position=np.zeros((samples, 1)),
            measured_position=np.zeros((samples, 1)),
        )

    episodes = [trajectory("short", 2), trajectory("long", 3), trajectory("odd", 4)]
    episode_mse = {
        "short": np.asarray([3.0, 5.0]),
        "long": np.asarray([0.0, 2.0]),
        "odd": np.asarray([1.0, 1.0]),
    }
    monkeypatch.setattr(evaluator, "_apply_population", lambda population: None)
    batches = []

    def evaluate_batch(batch, steps):
        batches.append([episode.experiment for episode in batch])
        world_sums = score_sums.values.reshape(2, 2)
        for slot, (episode, count) in enumerate(zip(batch, steps)):
            world_sums[slot] += episode_mse[episode.experiment] * count

    monkeypatch.setattr(evaluator, "_evaluate_batch", evaluate_batch)

    scores = evaluator.evaluate([{}, {}], episodes)

    # Three trajectories over two slots: a full batch, then a partial one.
    assert batches == [["odd", "long"], ["short"]]
    np.testing.assert_allclose(scores, [6.0 / 6.0, 12.0 / 6.0])


def test_newton_evaluator_rejects_a_buffer_without_scored_transitions():
    evaluator = NewtonPopulationEvaluator.__new__(NewtonPopulationEvaluator)
    evaluator.joint_names = ["hip"]
    evaluator.buffer_steps = 1
    trajectory = Trajectory(
        experiment="too-short",
        joint_names=["hip"],
        commanded_position=np.zeros((2, 1)),
        measured_position=np.zeros((2, 1)),
    )

    with pytest.raises(ValueError, match="at least one scored transition"):
        evaluator._trajectory_steps(trajectory)


def test_position_error_kernel_scores_each_slot_inside_its_window():
    # Two slots of one candidate: slot 0 scores steps [1, 3), slot 1 is padding.
    joint_q = wp.array([2.0, 3.0, 5.0, 7.0], dtype=wp.float32, device="cpu")
    joint_q_indices = wp.array([[0, 1], [2, 3]], dtype=wp.int32, device="cpu")
    measured = np.zeros((2, 3, 2))
    measured[0] = [[9.0, 9.0], [1.0, 1.0], [2.0, 4.0]]
    measured_positions = wp.array(measured, dtype=wp.float64, device="cpu")
    score_end = wp.array([3, 0], dtype=wp.int32, device="cpu")
    step = wp.zeros(1, dtype=wp.int32, device="cpu")
    score_sums = wp.zeros(2, dtype=wp.float64, device="cpu")
    active = wp.ones(1, dtype=wp.int32, device="cpu")

    for _ in range(4):
        wp.launch(
            _accumulate_position_error,
            dim=2,
            # buffer_steps=1, population_size=1
            inputs=[
                joint_q,
                joint_q_indices,
                measured_positions,
                score_end,
                step,
                active,
                1,
                1,
            ],
            outputs=[score_sums],
            device="cpu",
        )
        wp.launch(_advance_step, dim=1, inputs=[step, active], device="cpu")

    # Step 1: (2-1)^2 + (3-1)^2 = 5; step 2: (2-2)^2 + (3-4)^2 = 1.
    np.testing.assert_allclose(score_sums.numpy(), [6.0, 0.0])
    assert step.numpy()[0] == 4


def test_write_targets_kernel_maps_slots_and_holds_last_command():
    # Two candidates per slot, two slots, one joint; slot 1 ends after step 0.
    commands = wp.array(
        [[[10.0], [11.0], [12.0]], [[20.0], [21.0], [22.0]]],
        dtype=wp.float32,
        device="cpu",
    )
    last_step = wp.array([2, 0], dtype=wp.int32, device="cpu")
    step = wp.array([1], dtype=wp.int32, device="cpu")
    active = wp.ones(1, dtype=wp.int32, device="cpu")
    target_indices = wp.array([[4], [3], [2], [1]], dtype=wp.int32, device="cpu")
    joint_target_q = wp.full(5, -1.0, dtype=wp.float32, device="cpu")

    wp.launch(
        _write_targets,
        dim=4,
        inputs=[commands, last_step, step, active, 2, target_indices],
        outputs=[joint_target_q],
        device="cpu",
    )

    np.testing.assert_allclose(joint_target_q.numpy(), [-1.0, 20.0, 20.0, 11.0, 11.0])


@pytest.mark.parametrize("owns_pipeline", [False, True])
def test_newton_evaluator_restores_measured_pose_after_solver_reset(
    monkeypatch, owns_pipeline
):
    class FakeArray:
        def __init__(self, values):
            self.values = np.asarray(values, dtype=np.float32)

        def assign(self, values):
            self.values = np.asarray(values, dtype=np.float32)

        def zero_(self):
            self.values.fill(0.0)

    class FakeSolver:
        def __init__(self):
            self.reset_states = []
            self.collision_pipeline: SimpleNamespace | None = None

        def reset(self, state):
            self.reset_states.append(state)
            state.joint_q.assign([-1.0, -1.0])
            state.joint_qd.assign([1.0, 1.0])

    state = SimpleNamespace(
        joint_q=FakeArray([0.0, 0.0]),
        joint_qd=FakeArray([0.0, 0.0]),
    )
    state_next = SimpleNamespace(
        joint_q=FakeArray([0.0, 0.0]),
        joint_qd=FakeArray([0.0, 0.0]),
    )
    solver = FakeSolver()
    matching_resets = []
    solver.collision_pipeline = (
        SimpleNamespace(reset_contact_matching=lambda: matching_resets.append(True))
        if owns_pipeline
        else None
    )

    target_velocity = FakeArray([7.0, -4.0])
    context = SimpleNamespace(
        control=SimpleNamespace(joint_target_qd=target_velocity),
        model=object(),
        solver=solver,
        state=state,
        state_next=state_next,
    )
    evaluator = NewtonPopulationEvaluator.__new__(NewtonPopulationEvaluator)
    evaluator._simulation_context = cast(NewtonSimulationContext, context)
    evaluator._base_q = np.asarray([0.0, 0.0], dtype=np.float32)
    evaluator._base_qd = np.asarray([0.0, 0.0], dtype=np.float32)
    evaluator._joint_q_indices = np.asarray([[0], [1]])
    evaluator._joint_dof_indices = np.asarray([[0], [1]])
    evaluator._actuations = []
    evaluator.num_envs = 2
    evaluator._base_targets = np.asarray([4.0, 5.0], dtype=np.float32)
    evaluator._joint_target_q = cast(Any, FakeArray([0.0, 0.0]))
    step_resets = []
    evaluator._step = cast(Any, SimpleNamespace(zero_=lambda: step_resets.append(1)))
    target_writes = []
    monkeypatch.setattr(
        evaluator, "_launch_write_targets", lambda: target_writes.append(1)
    )
    fk_calls = []
    monkeypatch.setattr(
        simulation_module.newton,
        "eval_fk",
        lambda *args: fk_calls.append(args),
    )

    evaluator._reset(np.asarray([[0.75]], dtype=np.float32))

    np.testing.assert_array_equal(target_velocity.values, [0.0, 0.0])
    assert solver.reset_states == [state]
    assert step_resets == [1] and target_writes == [1]
    np.testing.assert_allclose(evaluator._joint_target_q.values, [4.0, 5.0])

    assert matching_resets == ([True] if owns_pipeline else [])
    assert fk_calls == [
        (context.model, state.joint_q, state.joint_qd, state),
        (context.model, state_next.joint_q, state_next.joint_qd, state_next),
    ]
    np.testing.assert_allclose(state.joint_q.values, [0.75, 0.75])
    np.testing.assert_allclose(state_next.joint_q.values, [0.75, 0.75])
    np.testing.assert_allclose(state.joint_qd.values, [0.0, 0.0])
    np.testing.assert_allclose(state_next.joint_qd.values, [0.0, 0.0])


def test_newton_evaluator_applies_candidates_and_scores_delayed_trajectories(
    monkeypatch,
):
    class FakeArray:
        def __init__(self, values):
            self.values = np.asarray(values, dtype=np.float32)
            self.numpy_calls = 0

        def numpy(self):
            self.numpy_calls += 1
            return self.values

        def assign(self, values):
            self.values = np.asarray(values, dtype=np.float32)

    class FakeSolver:
        def __init__(self):
            self.reset_states = []
            self.changed_flags = []

        def reset(self, state):
            self.reset_states.append(state)

        def notify_model_changed(self, flags):
            self.changed_flags.append(flags)

    class FakeContext:
        def __init__(self):
            self.model = SimpleNamespace(
                joint_q=FakeArray([0.0, 0.0, 0.0, 0.0]),
                joint_qd=FakeArray([0.0, 0.0, 0.0, 0.0]),
                joint_target_q=FakeArray([-9.0] * 6),
                joint_target_qd=None,
                joint_target_ke=FakeArray([0.0, 0.0, 0.0, 0.0]),
                joint_target_kd=FakeArray([0.0, 0.0, 0.0, 0.0]),
                joint_armature=FakeArray([0.0, 0.0, 0.0, 0.0]),
                joint_friction=FakeArray([0.0, 0.0, 0.0, 0.0]),
                joint_damping=FakeArray([0.0, 0.0, 0.0, 0.0]),
            )
            self.model.device = "cpu"
            # Real CPU Warp arrays, so the evaluator's own kernels run.
            self.state = SimpleNamespace(
                joint_q=wp.zeros(4, dtype=wp.float32, device="cpu"),
                joint_qd=wp.zeros(4, dtype=wp.float32, device="cpu"),
            )
            self.state_next = SimpleNamespace(
                joint_q=wp.zeros(4, dtype=wp.float32, device="cpu"),
                joint_qd=wp.zeros(4, dtype=wp.float32, device="cpu"),
            )
            self.control = SimpleNamespace(
                joint_target_q=wp.full(6, -9.0, dtype=wp.float32, device="cpu"),
                joint_target_qd=None,
            )
            self.captured_steps = []
            self.solver = FakeSolver()
            self.step_dts = []
            self.target_history = []
            self._simulated_positions = iter(
                (
                    [2.0, 3.0, 3.0, 4.0],
                    [3.0, 4.0, 4.0, 5.0],
                )
            )

        def set_after_interval(self, callback):
            self.after_interval = callback

        def capture_step_graph(self, *, dt, substeps):
            self.captured_steps.append((dt, substeps))

        def step(self, *, dt, substeps=1):
            physics_dt = dt / substeps
            for _ in range(substeps):
                self.step_dts.append(physics_dt)
                self.target_history.append(
                    np.array(self.control.joint_target_q.numpy(), copy=True)
                )
                if len(self.step_dts) % 2 == 0:
                    self.state.joint_q.assign(next(self._simulated_positions))
            self.after_interval(self.state)

    context = FakeContext()
    evaluator = NewtonPopulationEvaluator.__new__(NewtonPopulationEvaluator)
    evaluator.joint_names = ["hip", "knee"]
    evaluator.num_envs = 2
    evaluator.trajectory_slots = 1
    evaluator.world_count = 2
    evaluator.physics_dt = 0.001
    evaluator.control_substeps = 2
    evaluator.buffer_steps = 1
    evaluator.delay_steps = np.asarray([0, 1], dtype=np.int64)
    evaluator._simulation_context = cast(NewtonSimulationContext, context)
    evaluator._joint_q_indices = np.asarray([[0, 1], [2, 3]])
    evaluator._joint_dof_indices = np.asarray([[0, 1], [2, 3]])
    evaluator._joint_target_indices = np.asarray([[1, 2], [4, 5]])
    evaluator._base_q = np.zeros(4, dtype=np.float32)
    evaluator._base_qd = np.zeros(4, dtype=np.float32)
    evaluator._base_targets = np.full(6, -9.0, dtype=np.float32)
    evaluator._base_model_arrays = {
        model_array_name: np.zeros(4, dtype=np.float32)
        for model_array_name in evaluator._PASSIVE_ARRAYS.values()
    }
    evaluator._actuations = [
        NativePD(
            cast(Any, context.model),
            joint_names=evaluator.joint_names,
            dof_indices=evaluator._joint_dof_indices,
        )
    ]
    evaluator._initialize_device_buffers()
    monkeypatch.setattr(simulation_module.newton, "eval_fk", lambda *args: None)

    population: list[Candidate] = [
        {
            "hip": {
                "stiffness": 1.0,
                "damping": 2.0,
                "armature": 3.0,
                "dry_friction": 4.0,
                "viscous_friction": 5.0,
            },
            "knee": {
                "stiffness": 11.0,
                "damping": 12.0,
                "armature": 13.0,
                "dry_friction": 14.0,
                "viscous_friction": 15.0,
            },
        },
        {
            "hip": {
                "stiffness": 21.0,
                "damping": 22.0,
                "armature": 23.0,
                "dry_friction": 24.0,
                "viscous_friction": 25.0,
            },
            "knee": {
                "stiffness": 31.0,
                "damping": 32.0,
                "armature": 33.0,
                "dry_friction": 34.0,
                "viscous_friction": 35.0,
            },
        },
    ]
    trajectory = Trajectory(
        experiment=object(),
        joint_names=["hip", "knee"],
        commanded_position=np.asarray([[10.0, 100.0], [20.0, 200.0], [30.0, 300.0]]),
        measured_position=np.asarray([[1.0, 2.0], [2.0, 3.0], [3.0, 4.0]]),
    )

    uploads = []
    original_assign = wp.array.assign

    def track_assign(array, values):
        if array.ptr in (evaluator._commands.ptr, evaluator._measured.ptr):
            uploads.append(array)
        return original_assign(array, values)

    monkeypatch.setattr(wp.array, "assign", track_assign)
    delayed_calls = []
    original_delayed = evaluator._delayed_commands

    def delayed(episode):
        delayed_calls.append(episode)
        return original_delayed(episode)

    monkeypatch.setattr(evaluator, "_delayed_commands", delayed)
    scores = evaluator.evaluate(population, [trajectory])

    np.testing.assert_allclose(scores, [0.0, 1.0])
    np.testing.assert_allclose(context.model.joint_target_ke.values, [1, 11, 21, 31])
    np.testing.assert_allclose(context.model.joint_target_kd.values, [2, 12, 22, 32])
    np.testing.assert_allclose(context.model.joint_armature.values, [3, 13, 23, 33])
    np.testing.assert_allclose(context.model.joint_friction.values, [4, 14, 24, 34])
    np.testing.assert_allclose(context.model.joint_damping.values, [5, 15, 25, 35])
    expected_targets = np.asarray(
        [
            [-9.0, 10.0, 100.0, -9.0, 10.0, 100.0],
            [-9.0, 20.0, 100.0, -9.0, 20.0, 100.0],
        ]
    )
    np.testing.assert_allclose(context.target_history[::2], expected_targets)
    np.testing.assert_allclose(context.target_history[1::2], expected_targets)
    np.testing.assert_allclose(context.step_dts, [0.001] * 4)
    # The two-step trajectory grows the one-step buffers, which recaptures.
    assert evaluator._commands.shape == (1, 2, 2)
    assert context.captured_steps == [(pytest.approx(0.002), 2)]
    assert context.solver.reset_states == [context.state]
    assert len(context.solver.changed_flags) == 1

    # Identical episodes reuse prepared batches and resident device data.
    context._simulated_positions = iter(([2.0, 3.0, 3.0, 4.0], [3.0, 4.0, 4.0, 5.0]))
    repeated = evaluator.evaluate(population, [trajectory])
    np.testing.assert_allclose(repeated, scores)
    assert len(delayed_calls) == 1
    assert len(uploads) == 2

    # A new trajectory of the same shape replaces cached values, with no
    # allocation growth to hide stale measurements or delayed commands.
    changed = Trajectory(
        experiment="changed",
        joint_names=trajectory.joint_names,
        commanded_position=trajectory.commanded_position + 1,
        measured_position=trajectory.measured_position + 1,
    )
    context._simulated_positions = iter(([2.0, 3.0, 3.0, 4.0], [3.0, 4.0, 4.0, 5.0]))
    changed_scores = evaluator.evaluate(population, [changed])
    np.testing.assert_allclose(changed_scores, [1.0, 0.0])
    assert len(delayed_calls) == 2
    assert len(uploads) == 4
    np.testing.assert_allclose(
        context.target_history[-4], expected_targets[0] + np.asarray([0, 1, 1, 0, 1, 1])
    )


def test_external_controller_warns_about_ignored_velocity_limit(tmp_path):
    data = _config(tmp_path).model_dump()
    data["joint_parameters"][0]["controller"]["implementation"] = "external_implicit"
    with pytest.warns(UserWarning, match="velocity_limit.*not applied"):
        ActuatorSysIdConfig.model_validate(data)


def _cache_evaluator(monkeypatch, *, slots=2, capacity=8):
    """Replay real scoring kernels against commanded positions on CPU."""

    evaluator = NewtonPopulationEvaluator.__new__(NewtonPopulationEvaluator)
    evaluator.num_envs = 1
    evaluator.trajectory_slots = slots
    evaluator.world_count = slots
    evaluator.joint_names = ["hip"]
    evaluator.buffer_steps = 1
    evaluator.delay_steps = np.asarray([1], dtype=np.int64)
    evaluator.physics_dt = 1.0
    evaluator.control_substeps = 1
    evaluator._joint_q_indices = np.arange(slots).reshape(slots, 1)
    evaluator._joint_target_indices = evaluator._joint_q_indices.copy()
    evaluator._actuations = []
    captures = []
    context = SimpleNamespace(
        model=SimpleNamespace(device="cpu"),
        control=SimpleNamespace(
            joint_target_q=wp.zeros(slots, dtype=wp.float32, device="cpu")
        ),
        state=SimpleNamespace(joint_q=wp.zeros(slots, dtype=wp.float32, device="cpu")),
        set_after_interval=lambda callback: setattr(
            context, "after_interval", callback
        ),
        capture_step_graph=lambda **kwargs: captures.append(kwargs),
    )
    evaluator._simulation_context = cast(Any, context)
    evaluator._initialize_device_buffers()
    evaluator._allocate_trajectory_buffers(capacity)
    evaluator._capture_step_graph()
    captures.clear()

    def reset(initial):
        evaluator._step.zero_()
        evaluator._launch_write_targets()

    def step():
        wp.copy(context.state.joint_q, context.control.joint_target_q)
        context.after_interval(context.state)

    monkeypatch.setattr(evaluator, "_reset", reset)
    monkeypatch.setattr(evaluator, "_step_control_interval", step)
    monkeypatch.setattr(evaluator, "_apply_population", lambda population: None)
    return evaluator, captures


def _cache_trajectory(name, count, value):
    return Trajectory(
        experiment=name,
        joint_names=["hip"],
        commanded_position=np.full((count + 1, 1), value),
        measured_position=np.zeros((count + 1, 1)),
    )


def test_replay_groups_equal_lengths_stably_and_refreshes_on_reorder(monkeypatch):
    evaluator, _ = _cache_evaluator(monkeypatch)
    short = _cache_trajectory("short", 2, 1.0)
    first = _cache_trajectory("first", 6, 2.0)
    second = _cache_trajectory("second", 6, 3.0)
    episodes = [short, first, second]
    batches = []
    prepare = evaluator._prepare_batch

    def record(batch, steps):
        batches.append([(t.experiment, n) for t, n in zip(batch, steps)])
        return prepare(batch, steps)

    monkeypatch.setattr(evaluator, "_prepare_batch", record)
    for _ in range(2):
        np.testing.assert_allclose(evaluator.evaluate([{}], episodes), [66.0 / 11.0])
    assert batches == [[("first", 6), ("second", 6)], [("short", 2)]]
    assert episodes[0] is short
    episodes[1], episodes[2] = second, first
    np.testing.assert_allclose(evaluator.evaluate([{}], episodes), [66.0 / 11.0])
    assert batches[2:] == [[("second", 6), ("first", 6)], [("short", 2)]]


def test_replay_host_cache_retains_only_used_slot_prefixes(monkeypatch):
    evaluator, _ = _cache_evaluator(monkeypatch, capacity=100)
    episodes = [
        _cache_trajectory("short", 3, 2.0),
        _cache_trajectory("long", 6, 3.0),
        _cache_trajectory("partial", 2, 4.0),
    ]

    scores = evaluator.evaluate([{}], episodes)

    np.testing.assert_allclose(scores, [69.0 / 8.0])
    batches = list(evaluator._batch_cache.values())
    # No host storage is sized from the device's 100-step capacity, or from
    # another slot's longer trajectory.
    assert [array.shape for array in batches[0].commands] == [(6, 1), (3, 1)]
    assert [array.shape for array in batches[0].measured] == [(6, 1), (3, 1)]
    assert [array.shape for array in batches[1].commands] == [(2, 1), (2, 1)]
    assert sum(array.nbytes for array in batches[0].commands) == 36
    assert sum(array.nbytes for array in batches[0].measured) == 72


def test_replay_uploads_only_used_prefixes_without_changing_buffers(monkeypatch):
    evaluator, captures = _cache_evaluator(monkeypatch, capacity=100)
    episodes = [
        _cache_trajectory("short", 3, 2.0),
        _cache_trajectory("long", 6, 3.0),
        _cache_trajectory("partial", 2, 4.0),
    ]
    commands, measured = evaluator._commands, evaluator._measured
    commands.fill_(float("nan"))
    measured.fill_(float("nan"))
    original_assign = wp.array.assign
    upload_sizes = []

    def assign(array, values):
        if array.dtype in (wp.float32, wp.float64) and array.ndim >= 2:
            upload_sizes.append(np.asarray(values).size)
        return original_assign(array, values)

    monkeypatch.setattr(wp.array, "assign", assign)
    for _ in range(2):
        np.testing.assert_allclose(evaluator.evaluate([{}], episodes), [69.0 / 8.0])

    assert upload_sizes == [6, 6, 3, 3, 2, 2, 2, 2] * 2
    assert evaluator._commands is commands
    assert evaluator._measured is measured
    assert captures == []
    assert np.isnan(commands.numpy()[:, 6:]).all()
    assert np.isnan(measured.numpy()[:, 6:]).all()


@pytest.mark.parametrize("failed_array", ["_measured", "_last_step", "_score_end"])
def test_interrupted_batch_upload_restores_previous_batch_on_retry(
    monkeypatch, failed_array
):
    evaluator, _ = _cache_evaluator(monkeypatch, slots=1)
    first = _cache_trajectory("first", 3, 2.0)
    second = _cache_trajectory("second", 5, 5.0)
    # Keep the exact trajectory sequence and prepared batches throughout the
    # failure, as a normal multi-batch evaluation does.
    evaluator._cached_trajectories = (first, second)
    evaluator._score_sums.zero_()
    evaluator._evaluate_batch([first], [3])
    original_assign = wp.array.assign
    target = getattr(evaluator, failed_array)

    def assign(array, values):
        if array.ptr == target.ptr:
            raise RuntimeError("interrupted upload")
        return original_assign(array, values)

    with monkeypatch.context() as failure:
        failure.setattr(wp.array, "assign", assign)
        with pytest.raises(RuntimeError, match="interrupted upload"):
            evaluator._evaluate_batch([second], [5])

    evaluator._score_sums.zero_()
    evaluator._evaluate_batch([first], [3])
    np.testing.assert_allclose(evaluator._score_sums.numpy(), [8.0])
    np.testing.assert_allclose(evaluator._commands.numpy()[0, :3], [[2.0]] * 3)


def test_failed_buffer_growth_keeps_previous_pair_and_retries(monkeypatch):
    evaluator, captures = _cache_evaluator(monkeypatch, slots=1, capacity=3)
    short = _cache_trajectory("short", 3, 2.0)
    longer = _cache_trajectory("longer", 7, 3.0)
    np.testing.assert_allclose(evaluator.evaluate([{}], [short]), [4.0])
    commands, measured = evaluator._commands, evaluator._measured
    context = cast(Any, evaluator._simulation_context)
    hook = context.after_interval
    original_zeros = wp.zeros

    def zeros(shape, *, dtype, device):
        if dtype == wp.float64:
            raise MemoryError("measurement allocation")
        return original_zeros(shape, dtype=dtype, device=device)

    with monkeypatch.context() as failure:
        failure.setattr(wp, "zeros", zeros)
        with pytest.raises(MemoryError, match="measurement allocation"):
            evaluator.evaluate([{}], [longer])

    assert evaluator._commands is commands
    assert evaluator._measured is measured
    assert context.after_interval == hook
    assert captures == []
    np.testing.assert_allclose(evaluator.evaluate([{}], [short]), [4.0])
    np.testing.assert_allclose(evaluator.evaluate([{}], [longer]), [9.0])
    assert evaluator._commands.shape == evaluator._measured.shape == (1, 7, 1)
    assert len(captures) == 1


def test_failed_recapture_retries_without_reallocating_buffers(monkeypatch):
    evaluator, _ = _cache_evaluator(monkeypatch, slots=1, capacity=3)
    episode = _cache_trajectory("longer", 7, 3.0)
    context = cast(Any, evaluator._simulation_context)
    attempts = []

    def capture(**kwargs):
        attempts.append(kwargs)
        if len(attempts) == 1:
            raise RuntimeError("capture failed")

    monkeypatch.setattr(context, "capture_step_graph", capture)
    with pytest.raises(RuntimeError, match="capture failed"):
        evaluator.evaluate([{}], [episode])
    commands, measured = evaluator._commands, evaluator._measured

    np.testing.assert_allclose(evaluator.evaluate([{}], [episode]), [9.0])
    assert len(attempts) == 2
    assert evaluator._commands is commands
    assert evaluator._measured is measured
    np.testing.assert_allclose(evaluator.evaluate([{}], [episode]), [9.0])
    assert len(attempts) == 2


@pytest.mark.parametrize("has_previous_hook", [False, True])
def test_failed_constructor_capture_restores_previous_hook(
    tmp_path, monkeypatch, has_previous_hook
):
    prepared, _ = _cache_evaluator(monkeypatch)
    context = cast(Any, prepared._simulation_context)
    notifications = []
    previous = (
        (lambda state: notifications.append(state)) if has_previous_hook else None
    )
    context.after_interval = previous

    def initialize(evaluator, simulation_context):
        evaluator._simulation_context = simulation_context
        evaluator._joint_q_indices = prepared._joint_q_indices
        evaluator._joint_target_indices = prepared._joint_target_indices
        evaluator._actuations = []

    def fail_capture(**kwargs):
        raise RuntimeError("constructor capture failed")

    monkeypatch.setattr(NewtonPopulationEvaluator, "_initialize_simulation", initialize)
    monkeypatch.setattr(context, "capture_step_graph", fail_capture)
    config = _config(tmp_path)
    space = create_parameter_space(config)
    with pytest.raises(RuntimeError, match="constructor capture failed"):
        NewtonPopulationEvaluator(config, space, context)

    restored_hook = context.after_interval
    assert restored_hook is previous
    assert getattr(context, "_sysid_evaluator", None) is None
    if restored_hook is not None:
        restored_hook(context.state)
        assert notifications == [context.state]

    monkeypatch.setattr(context, "capture_step_graph", lambda **kwargs: None)
    evaluator = NewtonPopulationEvaluator(config, space, context)
    assert context._sysid_evaluator is evaluator
    assert context.after_interval == evaluator._after_interval
    with pytest.raises(RuntimeError, match="only one"):
        NewtonPopulationEvaluator(config, space, context)
    assert context.after_interval == evaluator._after_interval


def test_eager_only_actuation_keeps_working_after_buffer_growth(monkeypatch):
    evaluator, captures = _cache_evaluator(monkeypatch, slots=1, capacity=3)
    evaluator._actuations = cast(Any, [SimpleNamespace(is_graphable=lambda: False)])
    short = _cache_trajectory("short", 3, 2.0)
    longer = _cache_trajectory("longer", 7, 3.0)

    np.testing.assert_allclose(evaluator.evaluate([{}], [short]), [4.0])
    np.testing.assert_allclose(evaluator.evaluate([{}], [longer]), [9.0])
    np.testing.assert_allclose(evaluator.evaluate([{}], [longer]), [9.0])
    assert captures == []


def test_failed_evaluate_leaves_replay_hook_inactive(monkeypatch):
    evaluator, _ = _cache_evaluator(monkeypatch, slots=1)
    context = cast(Any, evaluator._simulation_context)
    step = evaluator._step_control_interval

    def fail_step():
        step()
        raise RuntimeError("rollout failed")

    monkeypatch.setattr(evaluator, "_step_control_interval", fail_step)
    with pytest.raises(RuntimeError, match="rollout failed"):
        evaluator.evaluate([{}], [_cache_trajectory("episode", 3, 2.0)])
    counter = evaluator._step.numpy().copy()
    sums = evaluator._score_sums.numpy().copy()
    evaluator._joint_target_q.fill_(17.0)
    context.after_interval(context.state)

    np.testing.assert_array_equal(evaluator._joint_target_q.numpy(), [17.0])
    np.testing.assert_array_equal(evaluator._step.numpy(), counter)
    np.testing.assert_array_equal(evaluator._score_sums.numpy(), sums)
