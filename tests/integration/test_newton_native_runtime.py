# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Physical characterization of the native MuJoCo sysID runtime."""

from __future__ import annotations

import copy
from pathlib import Path

import newton
import numpy as np
import pytest
import warp as wp

from anchor_bench.core.simulation import SimulationContext
from anchor_bench.core.simulation.newton_stepper import NewtonStepExecutor
from anchor_bench.core.simulation.registry import create_simulation_context
from anchor_bench.schema.actuator_sys_id import ActuatorSysIdConfig
from anchor_bench.tasks.actuator_sys_id.model import Candidate, Trajectory
from anchor_bench.tasks.actuator_sys_id.parameter_space import create_parameter_space
from anchor_bench.tasks.actuator_sys_id.simulation import NewtonPopulationEvaluator
from anchor_bench.tasks.actuator_sys_id.usd import write_identified_usd_layer
from tests.integration.usd_trajectory import _NewtonTrajectoryRunner

pytestmark = pytest.mark.integration


@pytest.fixture
def scalar_asset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Author a unit-mass horizontal slider, with no contacts or downloads."""

    monkeypatch.setattr(SimulationContext, "_instance", None)
    asset = tmp_path / "slider.usda"
    asset.write_text(
        """#usda 1.0
(
    defaultPrim = "Slider"
    metersPerUnit = 1
    upAxis = "Z"
)
def Xform "Slider" (
    prepend apiSchemas = ["PhysicsArticulationRootAPI"]
) {
    def Xform "base" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
    ) {
        float physics:mass = 1
        float3 physics:diagonalInertia = (0.1, 0.1, 0.1)
    }
    def Xform "carriage" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
    ) {
        float physics:mass = 1
        float3 physics:diagonalInertia = (0.1, 0.1, 0.1)
    }
    def PhysicsFixedJoint "root" {
        rel physics:body1 = </Slider/base>
    }
    def PhysicsPrismaticJoint "slide" {
        rel physics:body0 = </Slider/base>
        rel physics:body1 = </Slider/carriage>
        uniform token physics:axis = "X"
        float physics:lowerLimit = -10
        float physics:upperLimit = 10
    }
}
""",
        encoding="utf-8",
    )
    return asset


def _evaluator(
    config: ActuatorSysIdConfig, *, trajectory_count: int = 1
) -> NewtonPopulationEvaluator:
    context = create_simulation_context(
        config.simulation.type, config.simulation.usd_path, fixed_base=True
    )
    evaluator = context.create_sysid_evaluator(
        config, create_parameter_space(config), trajectory_count=trajectory_count
    )
    assert isinstance(evaluator, NewtonPopulationEvaluator)
    return evaluator


SOLVER_SETTINGS: dict[str, dict] = {
    "warp_mujoco": {
        "solver": "newton",
        "integrator": "implicitfast",
        "iterations": 10,
        "ls_iterations": 4,
    },
    "vbd": {"iterations": 10},
}


def _config(
    asset: Path,
    *,
    delay_ms: int = 0,
    buffer_time: float = 0.0,
    solver_type: str = "warp_mujoco",
    settings: dict | None = None,
    implementation: str = "native",
) -> ActuatorSysIdConfig:
    return ActuatorSysIdConfig.model_validate(
        {
            "type": "actuator_sys_id",
            "joint_parameters": [
                {
                    "names": ["slide"],
                    "controller": {
                        "type": "pd",
                        "implementation": implementation,
                        "delay_duration_ms": delay_ms,
                        "clamps": {"effort_limit": 1000.0, "velocity_limit": 100.0},
                        "stiffness": {"lower": 1.0, "upper": 100.0, "initial": 40.0},
                        "damping": {"lower": 0.0, "upper": 10.0, "initial": 2.0},
                    },
                    "parameters": {
                        "armature": {"lower": 0.0, "upper": 1.0, "initial": 0.1},
                        "dry_friction": {"lower": 0.0, "upper": 1.0, "initial": 0.0},
                        "viscous_friction": {
                            "lower": 0.0,
                            "upper": 2.0,
                            "initial": 0.0,
                        },
                    },
                }
            ],
            "optimizer": {
                "type": "python-cmaes",
                "sigma": 0.2,
                "max_iterations": 1,
                "epsilon": 0.001,
            },
            "simulation": {
                "type": "newton",
                "usd_path": str(asset),
                "physics_freq": 200,
                "control_freq": 100,
                "render_freq": 50,
                "solver": {
                    "type": solver_type,
                    "settings": settings
                    if settings is not None
                    else SOLVER_SETTINGS[solver_type],
                },
            },
            "num_envs": 2,
            "buffer_time": buffer_time,
            "output_dir": str(asset.parent / "output"),
            "dataset": {
                "type": "parquet",
                "source": "unused.parquet",
                "resampling": {"type": "uniform", "dt": 0.01},
            },
        }
    )


RUNTIMES = [
    ("warp_mujoco", "native"),
    ("warp_mujoco", "external_implicit"),
    ("vbd", "external_implicit"),
]


def _candidate(*, stiffness: float = 40.0, armature: float = 0.1) -> Candidate:
    return {
        "slide": {
            "stiffness": stiffness,
            "damping": 2.0,
            "armature": armature,
            "dry_friction": 0.0,
            "viscous_friction": 0.0,
        }
    }


def _trajectory(command: float, initial: float, *, samples: int = 25) -> Trajectory:
    return Trajectory(
        experiment=f"command={command},initial={initial}",
        joint_names=["slide"],
        commanded_position=np.full((samples, 1), command),
        measured_position=np.full((samples, 1), initial),
    )


@pytest.fixture
def two_slider_asset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Two independent horizontal sliders on one fixed base."""

    monkeypatch.setattr(SimulationContext, "_instance", None)
    asset = tmp_path / "two_sliders.usda"
    asset.write_text(
        """#usda 1.0
(
    defaultPrim = "Sliders"
    metersPerUnit = 1
    upAxis = "Z"
)
def Xform "Sliders" (
    prepend apiSchemas = ["PhysicsArticulationRootAPI"]
) {
    def Xform "base" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
    ) {
        float physics:mass = 1
        float3 physics:diagonalInertia = (0.1, 0.1, 0.1)
    }
    def Xform "a" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
    ) {
        float physics:mass = 1
        float3 physics:diagonalInertia = (0.1, 0.1, 0.1)
    }
    def Xform "b" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
    ) {
        float physics:mass = 1
        float3 physics:diagonalInertia = (0.1, 0.1, 0.1)
    }
    def PhysicsFixedJoint "root" {
        rel physics:body1 = </Sliders/base>
    }
    def PhysicsPrismaticJoint "slide_a" {
        rel physics:body0 = </Sliders/base>
        rel physics:body1 = </Sliders/a>
        uniform token physics:axis = "X"
        float physics:lowerLimit = -10
        float physics:upperLimit = 10
    }
    def PhysicsPrismaticJoint "slide_b" {
        rel physics:body0 = </Sliders/base>
        rel physics:body1 = </Sliders/b>
        uniform token physics:axis = "Y"
        float physics:lowerLimit = -10
        float physics:upperLimit = 10
    }
}
""",
        encoding="utf-8",
    )
    return asset


def test_mixed_groups_keep_native_gains_and_zero_external_ones(
    two_slider_asset: Path,
) -> None:
    data = _config(two_slider_asset).model_dump(mode="json")
    native_group = data["joint_parameters"][0]
    native_group["names"] = ["slide_a"]
    external_group = copy.deepcopy(native_group)
    external_group["names"] = ["slide_b"]
    external_group["controller"]["implementation"] = "external_implicit"
    data["joint_parameters"] = [native_group, external_group]
    config = ActuatorSysIdConfig.model_validate(data)
    joint = _candidate()["slide"]
    candidate: Candidate = {"slide_a": dict(joint), "slide_b": dict(joint)}
    episode = Trajectory(
        experiment="mixed",
        joint_names=["slide_a", "slide_b"],
        commanded_position=np.tile([[0.6, -0.4]], (25, 1)),
        measured_position=np.zeros((25, 2)),
    )

    with wp.ScopedDevice("cpu"):
        evaluator = _evaluator(config)
        model = evaluator._simulation_context.model
        assert model.joint_target_ke is not None
        ke = model.joint_target_ke.numpy()
        dofs = evaluator._joint_dof_indices
        np.testing.assert_allclose(ke[dofs[:, 0]], 40.0)
        np.testing.assert_allclose(ke[dofs[:, 1]], 0.0)
        assert [type(a).__name__ for a in evaluator._actuations] == [
            "NativePD",
            "ExternalImplicitPD",
        ]
        scores = evaluator.evaluate([candidate, candidate], [episode])

    assert np.isfinite(scores).all()


@pytest.mark.skipif(not wp.is_cuda_available(), reason="requires CUDA")
@pytest.mark.parametrize("mempool", [True, False])
def test_external_pd_runs_with_cuda_graph_capture(
    scalar_asset: Path, mempool: bool
) -> None:
    config = _config(scalar_asset, implementation="external_implicit")
    with wp.ScopedDevice("cuda:0"), wp.ScopedMempool("cuda:0", enable=mempool):
        evaluator = _evaluator(config)
        executor = evaluator._simulation_context._step_executor
        assert (executor._graph is not None) == mempool
        sliding = _candidate()
        sliding["slide"]["dry_friction"] = 0.8
        episode = _trajectory(0.6, 0.0)
        scores = evaluator.evaluate([_candidate(), sliding], [episode]).copy()
        swapped = evaluator.evaluate([sliding, _candidate()], [episode]).copy()
        # Physical friction alone changes the score. Verify the actuator
        # also used the swapped values in the end-of-step PD law.
        context = evaluator._simulation_context
        q, qd = context.state.joint_q, context.state.joint_qd
        effort = context.control.joint_f
        assert q is not None and qd is not None and effort is not None
        np.testing.assert_allclose(
            effort.numpy(), 40.0 * (0.6 - q.numpy()) - 2.0 * qd.numpy(), atol=1e-5
        )
    assert np.isfinite(scores).all()
    assert abs(scores[0] - scores[1]) > 1e-4
    np.testing.assert_allclose(swapped, scores[::-1], rtol=1e-5)


@pytest.mark.parametrize(("solver_type", "implementation"), RUNTIMES)
@pytest.mark.parametrize(
    "alternative",
    [_candidate(stiffness=80.0), _candidate(armature=0.8)],
    ids=["gain", "armature"],
)
def test_candidate_updates_change_each_world_response(
    scalar_asset: Path, alternative: Candidate, solver_type: str, implementation: str
) -> None:
    if solver_type == "vbd" and alternative == _candidate(armature=0.8):
        pytest.skip(
            "VBD local solve ignores all armature; block-sparse modes support revolute armature only"
        )
    # Dropping notify_model_changed, broadcasting world zero, or caching the
    # first population must change these physical scores and final positions.
    config = _config(
        scalar_asset, solver_type=solver_type, implementation=implementation
    )
    with wp.ScopedDevice("cpu"):
        evaluator = _evaluator(config)
        episode = _trajectory(0.6, 0.0)
        # CPU Warp arrays expose borrowed NumPy storage; retain a snapshot
        # before the next evaluation reuses the score buffer.
        first = evaluator.evaluate([_candidate(), alternative], [episode]).copy()
        first_q = evaluator._simulation_context.state.joint_q
        assert first_q is not None
        positions = first_q.numpy().copy()
        swapped = evaluator.evaluate([alternative, _candidate()], [episode]).copy()
        swapped_q = evaluator._simulation_context.state.joint_q
        assert swapped_q is not None

    assert np.isfinite(first).all() and np.isfinite(swapped).all()
    assert abs(first[0] - first[1]) > 1.0e-4
    assert abs(positions[0] - positions[1]) > 1.0e-3
    np.testing.assert_allclose(swapped, first[::-1], rtol=1.0e-5, atol=1.0e-8)
    np.testing.assert_allclose(
        swapped_q.numpy(), positions[::-1], rtol=1.0e-5, atol=1.0e-7
    )


@pytest.mark.parametrize(("solver_type", "implementation"), RUNTIMES)
def test_repeated_trajectory_reset_is_deterministic(
    scalar_asset: Path, solver_type: str, implementation: str
) -> None:
    # Resetting after restoring the measured pose, retaining velocity, or
    # leaking solver state across episodes breaks A/B/A repeatability.
    config = _config(
        scalar_asset,
        delay_ms=20,
        buffer_time=0.02,
        solver_type=solver_type,
        implementation=implementation,
    )
    with wp.ScopedDevice("cpu"):
        evaluator = _evaluator(config)
        population = [_candidate(), _candidate(stiffness=80.0, armature=0.4)]
        a = _trajectory(0.6, 0.23)
        b = _trajectory(-0.7, -0.47, samples=13)
        first = evaluator.evaluate(population, [a]).copy()
        first_q = evaluator._simulation_context.state.joint_q
        assert first_q is not None
        positions = first_q.numpy().copy()
        middle = evaluator.evaluate(population, [b]).copy()
        repeated = evaluator.evaluate(population, [a]).copy()
        repeated_q = evaluator._simulation_context.state.joint_q
        assert repeated_q is not None

    assert np.isfinite(middle).all()
    assert not np.allclose(middle, first)
    np.testing.assert_allclose(repeated, first, rtol=1.0e-6, atol=1.0e-9)
    np.testing.assert_allclose(repeated_q.numpy(), positions, rtol=1.0e-6, atol=1.0e-7)


@pytest.mark.parametrize(("solver_type", "implementation"), RUNTIMES)
@pytest.mark.parametrize("batch_size", [2, None], ids=["partial-batch", "all"])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda:0",
            marks=pytest.mark.skipif(
                not wp.is_cuda_available(), reason="requires CUDA"
            ),
        ),
    ],
)
def test_parallel_trajectories_match_one_at_a_time(
    scalar_asset: Path,
    monkeypatch: pytest.MonkeyPatch,
    solver_type: str,
    implementation: str,
    batch_size: int | None,
    device: str,
) -> None:
    # Leaking padded steps into scores, mapping worlds to the wrong slot, or
    # resetting every slot to one pose changes these against serial replay.
    config = _config(
        scalar_asset,
        delay_ms=20,
        buffer_time=0.02,
        solver_type=solver_type,
        implementation=implementation,
    )
    episodes = [
        _trajectory(0.6, 0.23),
        _trajectory(-0.7, -0.47, samples=13),
        _trajectory(0.2, 0.5, samples=31),
    ]
    population = [_candidate(), _candidate(stiffness=80.0, armature=0.4)]
    scores = {}
    for name, size in (("serial", 1), ("parallel", batch_size)):
        monkeypatch.setattr(SimulationContext, "_instance", None)
        batched = config.model_copy(update={"trajectory_batch_size": size})
        with wp.ScopedDevice(device):
            evaluator = _evaluator(batched, trajectory_count=len(episodes))
            prepared_batches = []
            prepare_batch = evaluator._prepare_batch

            def record_prepare(
                batch, steps, calls=prepared_batches, prepare=prepare_batch
            ):
                calls.append(tuple(id(episode) for episode in batch))
                return prepare(batch, steps)

            monkeypatch.setattr(evaluator, "_prepare_batch", record_prepare)
            scores[name] = evaluator.evaluate(population, episodes).copy()
            executor = evaluator._simulation_context._step_executor
            first_graph = executor._graph
            first_commands = evaluator._commands
            if device.startswith("cuda"):
                assert first_graph is not None
            longer = [*episodes[:2], _trajectory(0.2, 0.5, samples=43)]
            scores[name + "_longer"] = evaluator.evaluate(population, longer).copy()
            assert evaluator._commands is not first_commands
            assert evaluator._commands.shape[1] == 42
            if device.startswith("cuda"):
                assert executor._graph is not None
                assert executor._graph is not first_graph
            # Repeated generations reuse every prepared batch, including a
            # final partial batch that must replace the full batch's data.
            expected_batches = (
                len(episodes) + evaluator.trajectory_slots - 1
            ) // evaluator.trajectory_slots
            assert len(prepared_batches) == 2 * expected_batches
            repeated = evaluator.evaluate(population, longer)
            np.testing.assert_allclose(
                repeated, scores[name + "_longer"], rtol=1.0e-12, atol=0.0
            )
            assert len(prepared_batches) == 2 * expected_batches
        assert evaluator.trajectory_slots == (size or len(episodes))

    assert np.isfinite(scores["serial"]).all()
    assert abs(scores["serial"][0] - scores["serial"][1]) > 1.0e-4
    np.testing.assert_allclose(
        scores["parallel"], scores["serial"], rtol=1.0e-12, atol=0.0
    )
    np.testing.assert_allclose(
        scores["parallel_longer"], scores["serial_longer"], rtol=1.0e-12, atol=0.0
    )


@pytest.mark.parametrize("batch_size", [None, 99])
def test_trajectory_batch_size_caps_allocated_worlds(
    scalar_asset: Path, batch_size: int | None
) -> None:
    config = _config(scalar_asset).model_copy(
        update={"trajectory_batch_size": batch_size}
    )
    with wp.ScopedDevice("cpu"):
        evaluator = _evaluator(config, trajectory_count=3)
    assert evaluator.trajectory_slots == 3
    assert evaluator.world_count == config.num_envs * 3
    assert evaluator._simulation_context.model.world_count == config.num_envs * 3
    assert evaluator._commands.shape == (3, 1, 1)


def test_second_evaluator_cannot_steal_single_transition_hook(
    scalar_asset: Path,
) -> None:
    config = _config(scalar_asset)
    with wp.ScopedDevice("cpu"):
        evaluator = _evaluator(config)
        context = evaluator._simulation_context
        with pytest.raises(RuntimeError, match="one.*evaluator"):
            NewtonPopulationEvaluator(config, create_parameter_space(config), context)
        scores = evaluator.evaluate(
            [_candidate(), _candidate()], [_trajectory(0.6, 0.5, samples=2)]
        )
        assert evaluator._commands.shape[1] == 1
    assert np.all(scores > 0)


def _native_runtime(
    asset: Path, device: str
) -> tuple[
    newton.Model, newton.solvers.SolverMuJoCo, newton.Control, NewtonStepExecutor
]:
    """Build a separate native runtime for explicit command scheduling."""

    with wp.ScopedDevice(device):
        template = newton.ModelBuilder()
        newton.solvers.SolverMuJoCo.register_custom_attributes(template)
        template.add_usd(str(asset), floating=False)
        index = next(
            i
            for i, label in enumerate(template.joint_label)
            if label.endswith("/slide")
        )
        dof = template.joint_qd_start[index]
        template.joint_target_mode[dof] = int(newton.JointTargetMode.POSITION)
        template.joint_target_ke[dof] = 40.0
        template.joint_target_kd[dof] = 2.0
        template.joint_armature[dof] = 0.1
        template.joint_effort_limit[dof] = 1000.0
        template.joint_velocity_limit[dof] = 100.0
        builder = newton.ModelBuilder()
        newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
        builder.replicate(template, copy_count=2)
        model = builder.finalize()
        solver = newton.solvers.SolverMuJoCo(
            model,
            solver="newton",
            integrator="implicitfast",
            iterations=10,
            ls_iterations=4,
        )
        control = model.control()
        executor = NewtonStepExecutor(
            model=model,
            solver=solver,
            state=model.state(),
            state_next=model.state(),
            control=control,
            contacts=None,
        )
    return model, solver, control, executor


def _reset_native(
    model: newton.Model,
    solver: newton.solvers.SolverMuJoCo,
    executor: NewtonStepExecutor,
    *,
    q: float,
    qd: float = 0.0,
) -> None:
    solver.reset(executor.state)
    for state in (executor.state, executor.state_next):
        assert state.joint_q is not None and state.joint_qd is not None
        state.joint_q.assign(np.full(2, q, dtype=np.float32))
        state.joint_qd.assign(np.full(2, qd, dtype=np.float32))
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)


def test_native_mujoco_delay_and_buffer_match_explicit_physical_rollout(
    scalar_asset: Path,
) -> None:
    # An off-by-one delay, scoring the warmup prefix, or scoring the final
    # unused command fails against this literal six-transition schedule.
    config = _config(scalar_asset, delay_ms=20, buffer_time=0.02)
    episode = Trajectory(
        experiment="two-step-delay",
        joint_names=["slide"],
        commanded_position=np.array(
            [[0.3], [-0.2], [0.5], [0.1], [-0.4], [0.2], [9.0]]
        ),
        measured_position=np.array(
            [[0.15], [19.0], [-13.0], [0.3], [-0.15], [0.05], [-0.2]]
        ),
    )
    with wp.ScopedDevice("cpu"):
        evaluator = _evaluator(config)
        scores = evaluator.evaluate([_candidate(), _candidate()], [episode])
        model, solver, control, executor = _native_runtime(scalar_asset, "cpu")
        _reset_native(model, solver, executor, q=0.15)
        assert control.joint_target_q is not None
        positions = []
        for target in [0.3, 0.3, 0.3, -0.2, 0.5, 0.1]:
            control.joint_target_q.assign(np.full(2, target, dtype=np.float32))
            executor.step(dt=0.01, substeps=2)
            assert executor.state.joint_q is not None
            positions.append(executor.state.joint_q.numpy().copy())

    # The first two transitions are deliberately huge measurement outliers.
    expected = np.mean(
        np.square(
            np.asarray(positions)[2:] - np.array([0.3, -0.15, 0.05, -0.2])[:, None]
        ),
        axis=0,
    )
    assert np.isfinite(expected).all() and np.all(expected > 0.01)
    np.testing.assert_allclose(scores, expected, rtol=1.0e-5, atol=1.0e-8)


@pytest.mark.parametrize("substeps", [3, 4], ids=["odd", "even"])
def test_native_mujoco_cuda_graph_matches_eager_with_live_candidates(
    scalar_asset: Path, substeps: int
) -> None:
    # Frozen capture-time properties/targets, swapped state identities, or an
    # omitted odd-step copy fail against an independent eager native solver.
    devices = wp.get_cuda_devices()
    if not devices:
        pytest.skip(
            "Warp detected no CUDA device; native CUDA graph coverage requires CUDA"
        )
    device = devices[0].alias
    eager = _native_runtime(scalar_asset, device)
    captured = _native_runtime(scalar_asset, device)
    for model, solver, control, executor in (eager, captured):
        assert model.device.is_cuda and not solver.use_mujoco_cpu
        assert control.joint_target_q is not None
        control.joint_target_q.assign(np.array([0.6, -0.2], dtype=np.float32))
        # Compile and allocate outside capture, then restore physical state.
        for _ in range(2):
            executor.step(dt=0.01, substeps=substeps)
        _reset_native(model, solver, executor, q=0.15, qd=0.2)

    graph_executor = captured[3]
    canonical = graph_executor.state
    graph_executor.capture_graph(dt=0.01, substeps=substeps)
    assert graph_executor._graph is not None
    previous = None
    for gains, armatures, targets in [
        ([40.0, 40.0], [0.1, 0.1], [0.6, -0.2]),
        ([80.0, 10.0], [0.1, 0.1], [0.6, -0.2]),
        ([80.0, 10.0], [0.8, 1.0], [0.6, -0.2]),
        ([80.0, 10.0], [0.8, 1.0], [-0.5, 0.4]),
    ]:
        results = []
        for model, solver, control, executor in (eager, captured):
            assert model.joint_target_ke is not None
            assert model.joint_armature is not None
            assert control.joint_target_q is not None
            model.joint_target_ke.assign(np.asarray(gains, dtype=np.float32))
            model.joint_armature.assign(np.asarray(armatures, dtype=np.float32))
            control.joint_target_q.assign(np.asarray(targets, dtype=np.float32))
            solver.notify_model_changed(
                newton.ModelFlags.JOINT_DOF_PROPERTIES
                | newton.ModelFlags.ACTUATOR_PROPERTIES
            )
            _reset_native(model, solver, executor, q=0.15, qd=0.2)
            states = []
            for _ in range(12):
                if executor is graph_executor:
                    executor.step(dt=0.01, substeps=substeps)
                else:
                    # Independent eager one-substep intervals expose an odd
                    # interval that forgets to restore the canonical buffer.
                    for _ in range(substeps):
                        executor.step(dt=0.01 / substeps, substeps=1)
                assert executor.state.joint_q is not None
                assert executor.state.joint_qd is not None
                states.append(
                    np.stack(
                        (
                            executor.state.joint_q.numpy(),
                            executor.state.joint_qd.numpy(),
                        )
                    )
                )
                if executor is graph_executor:
                    assert executor.state is canonical
            results.append(np.asarray(states))
        assert np.isfinite(results).all()
        np.testing.assert_allclose(results[1], results[0], rtol=2.0e-5, atol=2.0e-6)
        if previous is not None:
            assert np.all(np.abs(results[1][-1, 0] - previous) > 1.0e-4)
        previous = results[1][-1, 0].copy()


@pytest.mark.parametrize("authored_options", [False, True], ids=["defaults", "usd"])
def test_native_mujoco_omitted_options_preserve_legacy_physics(
    scalar_asset: Path, authored_options: bool
) -> None:
    if authored_options:
        scalar_asset.write_text(
            scalar_asset.read_text().replace(
                'def Xform "Slider"',
                '''def PhysicsScene "scene" {
    custom token mjc:option:integrator = "euler"
    custom token mjc:option:solver = "cg"
}
def Xform "Slider"''',
                1,
            )
        )
    config = _config(scalar_asset, settings={"iterations": 10, "ls_iterations": 4})
    with wp.ScopedDevice("cpu"):
        evaluator = _evaluator(config)
        context = evaluator._simulation_context
        # Assert what actually reached MuJoCo, beyond matching constructor kwargs.
        actual_solver = context.solver
        assert isinstance(actual_solver, newton.solvers.SolverMuJoCo)
        assert actual_solver.mj_model.opt.integrator == 3  # implicitfast
        assert actual_solver.mj_model.opt.solver == 2  # Newton
        episode = _trajectory(0.6, 0.15)
        scores = evaluator.evaluate([_candidate(), _candidate()], [episode]).copy()
        actual_q = context.state.joint_q
        assert actual_q is not None
        positions = actual_q.numpy().copy()

        # This independently constructs the solver with the exact pre-PR options.
        model, solver, control, executor = _native_runtime(scalar_asset, "cpu")
        _reset_native(model, solver, executor, q=0.15)
        assert control.joint_target_q is not None
        control.joint_target_q.assign(np.full(2, 0.6, dtype=np.float32))
        errors = []
        for _ in range(24):
            executor.step(dt=0.01, substeps=2)
            assert executor.state.joint_q is not None
            errors.append(np.square(executor.state.joint_q.numpy().copy() - 0.15))
        assert executor.state.joint_q is not None
        expected_positions = executor.state.joint_q.numpy().copy()

    np.testing.assert_allclose(
        scores, np.mean(errors, axis=0), rtol=1.0e-5, atol=1.0e-8
    )
    np.testing.assert_allclose(positions, expected_positions, rtol=1.0e-5, atol=1.0e-7)


def test_native_mujoco_explicit_null_options_use_authored_usd(
    scalar_asset: Path,
) -> None:
    scalar_asset.write_text(
        scalar_asset.read_text().replace(
            'def Xform "Slider"',
            '''def PhysicsScene "scene" {
    custom token mjc:option:integrator = "euler"
    custom token mjc:option:solver = "cg"
}
def Xform "Slider"''',
            1,
        )
    )
    config = _config(
        scalar_asset,
        settings={
            "integrator": None,
            "solver": None,
            "iterations": 10,
            "ls_iterations": 4,
        },
    )
    with wp.ScopedDevice("cpu"):
        evaluator = _evaluator(config)
        solver = evaluator._simulation_context.solver
        assert isinstance(solver, newton.solvers.SolverMuJoCo)
        assert solver.mj_model.opt.integrator == 0  # Euler from USD
        assert solver.mj_model.opt.solver == 1  # CG from USD


@pytest.mark.parametrize("explicit_null", [False, True], ids=["omitted", "null"])
def test_exported_usd_replay_preserves_mujoco_solver_options(
    scalar_asset: Path, explicit_null: bool
) -> None:
    # Bypassing adapter defaults changes exported replay physics; treating an
    # explicit null as omitted instead discards the authored scene options.
    scalar_asset.write_text(
        scalar_asset.read_text().replace(
            'def Xform "Slider"',
            '''def PhysicsScene "scene" {
    custom token mjc:option:integrator = "euler"
    custom token mjc:option:solver = "cg"
}
def Xform "Slider"''',
            1,
        )
    )
    config = _config(scalar_asset, settings={"iterations": 10, "ls_iterations": 4})
    if explicit_null:
        config.simulation.solver.settings.update({"integrator": None, "solver": None})
    candidate = _candidate()
    identified = write_identified_usd_layer(
        scalar_asset,
        scalar_asset.parent / "identified.usda",
        candidate,
        {"slide": config.joint_parameters[0].controller.clamps},
        config.model_dump_json(),
    )
    replay_config = config.model_copy(
        update={
            "simulation": config.simulation.model_copy(
                update={"usd_path": str(identified)}
            )
        }
    )
    episode = _trajectory(0.6, 0.15)
    with wp.ScopedDevice("cpu"):
        evaluator = _evaluator(config)
        scores = evaluator.evaluate([candidate, candidate], [episode]).copy()
        runner = _NewtonTrajectoryRunner(replay_config)
        positions = runner.simulate(episode)
        score_start = runner.score_start_index
        replay_mse = np.mean(
            np.square(positions[score_start:] - episode.measured_position[score_start:])
        )
        replay_solver = runner._solver
        assert isinstance(replay_solver, newton.solvers.SolverMuJoCo)

    np.testing.assert_allclose(replay_mse, scores, rtol=1.0e-5, atol=1.0e-8)
    assert replay_solver.mj_model.opt.integrator == (0 if explicit_null else 3)
    assert replay_solver.mj_model.opt.solver == (1 if explicit_null else 2)


@pytest.mark.parametrize("solve", ["block_sparse_joints", "block_sparse_levels"])
def test_sparse_vbd_rejects_prismatic_armature_during_initialization(
    scalar_asset: Path, solve: str
) -> None:
    config = _config(
        scalar_asset,
        solver_type="vbd",
        settings={"iterations": 10, "rigid_articulation_solve": solve},
    )
    # Even an initial zero must not allow subsequent ineffective fitted values.
    config.joint_parameters[0].parameters.armature.initial = 0.0
    with (
        wp.ScopedDevice("cpu"),
        pytest.raises(
            ValueError, match=r"joint_parameters\[0\]\.parameters\.armature.*slide"
        ),
    ):
        _evaluator(config)


@pytest.mark.parametrize("solve", ["block_sparse_joints", "block_sparse_levels"])
def test_sparse_vbd_accepts_prismatic_armature_pinned_to_zero(
    scalar_asset: Path, solve: str
) -> None:
    config = _config(
        scalar_asset,
        solver_type="vbd",
        settings={"iterations": 10, "rigid_articulation_solve": solve},
    )
    armature = config.joint_parameters[0].parameters.armature
    armature.lower = armature.upper = armature.initial = 0.0
    with wp.ScopedDevice("cpu"):
        evaluator = _evaluator(config)
        scores = evaluator.evaluate(
            [_candidate(armature=0.0), _candidate(stiffness=80.0, armature=0.0)],
            [_trajectory(0.1, 0.0)],
        )
    assert np.isfinite(scores).all()
    assert abs(scores[0] - scores[1]) > 1.0e-5


@pytest.mark.parametrize("solve", ["block_sparse_joints", "block_sparse_levels"])
def test_sparse_vbd_revalidates_finalized_model_armature(
    scalar_asset: Path, solve: str
) -> None:
    config = _config(
        scalar_asset,
        solver_type="vbd",
        settings={"iterations": 10, "rigid_articulation_solve": solve},
    )
    armature = config.joint_parameters[0].parameters.armature
    armature.lower = armature.upper = armature.initial = 0.0
    with wp.ScopedDevice("cpu"):
        evaluator = _evaluator(config)
        widened = config.model_copy(deep=True)
        widened.joint_parameters[0].parameters.armature.upper = 1.0
        with pytest.raises(RuntimeError, match="only one system identification"):
            _evaluator(widened)
        # The context owns one evaluator. Exercise finalized-model validation
        # directly so this branch remains covered without replacing its owner.
        evaluator.config = widened
        with pytest.raises(ValueError, match=r"parameters\.armature.*slide"):
            evaluator._validate_vbd_armature(evaluator._simulation_context.model)
        evaluator.config = config
        scores = evaluator.evaluate(
            [_candidate(armature=0.0), _candidate(stiffness=80.0, armature=0.0)],
            [_trajectory(0.1, 0.0)],
        )
    assert np.isfinite(scores).all()
    assert abs(scores[0] - scores[1]) > 1.0e-5


@pytest.mark.parametrize("solve", ["block_sparse_joints", "block_sparse_levels"])
def test_vbd_revolute_armature_updates_follow_candidate_worlds(
    scalar_asset: Path, solve: str
) -> None:
    """Sparse VBD must read each world's updated revolute rotor inertia."""
    scalar_asset.write_text(
        scalar_asset.read_text()
        .replace("PhysicsPrismaticJoint", "PhysicsRevoluteJoint")
        .replace('physics:axis = "X"', 'physics:axis = "Z"'),
        encoding="utf-8",
    )
    config = _config(
        scalar_asset,
        solver_type="vbd",
        settings={"iterations": 10, "rigid_articulation_solve": solve},
    )
    population = [_candidate(armature=0.0), _candidate(armature=0.8)]
    with wp.ScopedDevice("cpu"):
        evaluator = _evaluator(config)
        changed_bounds = config.model_copy(deep=True)
        changed_bounds.joint_parameters[0].parameters.armature.upper = 2.0
        with pytest.raises(RuntimeError, match="only one system identification"):
            _evaluator(changed_bounds)
        evaluator.config = changed_bounds
        evaluator._validate_vbd_armature(evaluator._simulation_context.model)
        trajectory = _trajectory(0.1, 0.0)
        first = evaluator.evaluate(population, [trajectory]).copy()
        q = evaluator._simulation_context.state.joint_q
        assert q is not None
        positions = q.numpy().copy()
        swapped = evaluator.evaluate(population[::-1], [trajectory]).copy()
        swapped_q = evaluator._simulation_context.state.joint_q
        assert swapped_q is not None
        swapped_positions = swapped_q.numpy().copy()
    assert np.isfinite(first).all()
    assert abs(first[0] - first[1]) > 1.0e-5
    assert abs(positions[0] - positions[1]) > 1.0e-3
    np.testing.assert_allclose(swapped, first[::-1], rtol=1.0e-5, atol=1.0e-8)
    np.testing.assert_allclose(
        swapped_positions, positions[::-1], rtol=1.0e-5, atol=1.0e-7
    )


def test_vbd_episode_reset_discards_owned_contact_matching(scalar_asset: Path) -> None:
    """A new episode must not match contacts saved by the previous episode."""
    source = scalar_asset.read_text()
    carriage_end = source.index("\n    }", source.index('def Xform "carriage"'))
    source = (
        source[:carriage_end]
        + """
        def Cube "collider" (prepend apiSchemas = ["PhysicsCollisionAPI"]) {
            double size = 0.2
        }
"""
        + source[carriage_end:]
    )
    source += """
def Cube "floor" (prepend apiSchemas = ["PhysicsCollisionAPI"]) {
    double size = 2
    double3 xformOp:translate = (0, 0, -0.15)
    double3 xformOp:scale = (1, 1, 0.1)
    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
}
"""
    scalar_asset.write_text(source, encoding="utf-8")
    config = _config(
        scalar_asset,
        solver_type="vbd",
        settings={"iterations": 10, "rigid_contact_history": True},
        implementation="external_implicit",
    )
    with wp.ScopedDevice("cpu"):
        evaluator = _evaluator(config)
        context = evaluator._simulation_context
        pipeline = context.solver.collision_pipeline
        assert pipeline is not None
        contacts = pipeline.contacts()
        pipeline.collide(context.state, contacts)
        pipeline.collide(context.state, contacts)
        count = int(contacts.rigid_contact_count.numpy()[0])
        assert count > 0
        matches = contacts.rigid_contact_match_index
        assert matches is not None
        assert np.any(matches.numpy()[:count] >= 0)
        evaluator._reset(np.asarray([[0.0]], dtype=np.float32))
        pipeline.collide(context.state, contacts)
        count = int(contacts.rigid_contact_count.numpy()[0])
        assert count > 0
        assert np.all(matches.numpy()[:count] == -1)


@pytest.mark.parametrize("interval", [0, 3])
@pytest.mark.parametrize("replay", [False, True], ids=["fitting", "replay"])
def test_sparse_mujoco_updates_are_rejected_in_fitting_and_replay(
    scalar_asset: Path, interval: int, replay: bool
) -> None:
    config = _config(scalar_asset, settings={"update_data_interval": interval})
    with (
        wp.ScopedDevice("cpu"),
        pytest.raises(ValueError, match=r"settings\.update_data_interval"),
    ):
        if replay:
            _NewtonTrajectoryRunner(config)
        else:
            _evaluator(config)


def test_string_determinism_reaches_native_solver_as_enum(scalar_asset: Path) -> None:
    config = _config(
        scalar_asset,
        settings={"deterministic": "run_to_run"},
    )
    with wp.ScopedDevice("cpu"):
        evaluator = _evaluator(config)
        solver = evaluator._simulation_context.solver
        assert isinstance(solver, newton.solvers.SolverMuJoCo)
        assert solver._deterministic is wp.DeterministicMode.RUN_TO_RUN
        episode = _trajectory(0.15, 0.15, samples=3)
        first = evaluator.evaluate([_candidate(), _candidate()], [episode]).copy()
        repeated = evaluator.evaluate([_candidate(), _candidate()], [episode]).copy()
    np.testing.assert_allclose(first, 0.0, atol=1.0e-12)
    np.testing.assert_allclose(repeated, first, atol=1.0e-12)


@pytest.mark.parametrize(("solver_type", "implementation"), RUNTIMES)
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda:0",
            marks=pytest.mark.skipif(
                not wp.is_cuda_available(), reason="requires CUDA"
            ),
        ),
    ],
)
def test_direct_context_steps_preserve_targets_outside_replay(
    scalar_asset, solver_type, implementation, device
):
    config = _config(
        scalar_asset, solver_type=solver_type, implementation=implementation
    )
    with wp.ScopedDevice(device):
        evaluator = _evaluator(config)
        context = evaluator._simulation_context
        targets = context.control.joint_target_q
        assert targets is not None
        if device.startswith("cuda"):
            assert context._step_executor._graph is not None
        targets.fill_(0.75)
        context.step(dt=evaluator.control_dt, substeps=evaluator.control_substeps)
        np.testing.assert_allclose(targets.numpy(), [0.75, 0.75])
        np.testing.assert_array_equal(evaluator._step.numpy(), [0])
        np.testing.assert_array_equal(evaluator._score_sums.numpy(), [0.0, 0.0])

        population = [_candidate(), _candidate(stiffness=80.0)]
        episodes = [_trajectory(0.6, 0.23)]
        scores = evaluator.evaluate(population, episodes).copy()
        counter = evaluator._step.numpy().copy()
        sums = evaluator._score_sums.numpy().copy()
        targets.fill_(0.25)
        context.step(dt=evaluator.control_dt, substeps=evaluator.control_substeps)
        np.testing.assert_allclose(targets.numpy(), [0.25, 0.25])
        np.testing.assert_array_equal(evaluator._step.numpy(), counter)
        np.testing.assert_array_equal(evaluator._score_sums.numpy(), sums)
        repeated = evaluator.evaluate(population, episodes)
        np.testing.assert_allclose(repeated, scores, rtol=1.0e-12, atol=0.0)
