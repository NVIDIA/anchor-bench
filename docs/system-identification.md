# Actuator system identification

The `actuator_sys_id` task fits actuator and PD-controller parameters by
replaying recorded joint commands across a CMA-ES population of replicated
Newton worlds. The objective minimizes position mean squared error against the
recorded state.

Newton's simulation components are included in the default Anchor Bench
installation.

The Newton dependency is pinned to revision
[`1e5036c48ec92d44782dfe0f448dc25d64984b58`](https://github.com/skulkar22/newton/commit/1e5036c48ec92d44782dfe0f448dc25d64984b58)
of the `dev/rigid-vbd-integration` branch in `skulkar22/newton`. Installing
Anchor Bench resolves that exact revision rather than the moving branch head.
The current sysID configuration continues to use MuJoCo.

## Run the included example

The maintained SO-101 example includes its source USD and selects three
revision-pinned training trajectories from Anchor-Lab. From the repository
root, run:

```bash
uv run anchor-bench \
  --config examples/system_identification/so101.yaml \
  --output outputs/so101_actuator_sysid
```

The configuration evaluates up to 100 CMA-ES generations with a population of
64 candidates and may stop earlier when it reaches the configured convergence target.
The first run downloads the trajectories into the Hugging Face cache; later
runs reuse the cached files.

## Configuration

A single-joint configuration has this shape (replace the example paths with
real assets):

```yaml
type: actuator_sys_id
joint_parameters:
  - names: [hip]
    controller:
      type: pd
      clamps:
        effort_limit: 120.0
        velocity_limit: 30.0
      stiffness: {lower: 1.0, upper: 100.0, initial: 20.0}
      damping: {lower: 0.0, upper: 10.0}
    parameters:
      dry_friction: {lower: 0.0, upper: 1.0}
      viscous_friction: {lower: 0.0, upper: 1.0}
      armature: {lower: 0.0, upper: 0.1}

optimizer:
  type: python-cmaes
  sigma: 0.5
  max_iterations: 100
  epsilon: 0.001

simulation:
  type: newton
  usd_path: path/to/robot.usda
  physics_freq: 1000
  control_freq: 200
  render_freq: 60
  solver:
    type: warp_mujoco
    settings:
      solver: newton
      integrator: implicitfast
      iterations: 10
      ls_iterations: 4

dataset:
  type: parquet
  source: path/to/recording.parquet
  joint_name_mapping:
    recorded_hip: hip
  resampling:
    type: uniform
    dt: 0.005
```

The recording must provide `<joint>/command_q` and `<joint>/actual_q` fields for
every configured joint and at least two aligned samples per experiment. The
dataset resampling interval must equal `1 / control_freq`; in this example,
both are 0.005 seconds. Joint names must be unique across parameter groups and
must match the canonical names produced by the dataset loader and authored in
the USD.

Optional top-level settings include `num_envs`, `trajectory_batch_size`,
`buffer_time`, `seed`, `output_dir`, descriptive tags, and an
[`mlops` block](mlops.md). `num_envs` is the CMA-ES population size: at least
two, defaulting to 64.

Each generation replays every trajectory for every candidate, using one
Newton world per (candidate, trajectory slot) pair. The simulation holds
`num_envs × slots` worlds. `slots` is the number of trajectories when
`trajectory_batch_size` is omitted; otherwise, it is the configured batch
size capped at the number of trajectories. The default replays all trajectories
in one rollout. A smaller batch size reduces concurrent worlds and their GPU
memory use, while reducing parallelism. Equal-length trajectories can benefit
from replaying together through better GPU utilization. Batching preserves the
same objective.

Each batch steps all allocated worlds until its longest trajectory ends. A
shorter trajectory holds its last command and stops contributing to the score
once it ends; score masks do not remove its physics work. Unused slots in a
partial final batch also continue stepping without contributing to the score.
For example, 31 trajectories of 100 transitions and one of 10,000 transitions
require `32 × 10,000 = 320,000` world-intervals per candidate in the default
batch, compared with `31 × 100 + 10,000 = 13,100` when replayed one at a time.
For strongly uneven lengths, set `trajectory_batch_size: 1` to avoid this
padding work, or choose a smaller batch to limit it while retaining some
trajectory parallelism. The best size depends on trajectory lengths and GPU
utilization as well as available memory.

`buffer_time` excludes an aligned prefix of each recorded trajectory from the
objective while still replaying its commands, allowing the simulated state to
settle without advancing it ahead of the measurements.

`simulation.solver.type` selects the Newton solver (`warp_mujoco` or `vbd`).
`simulation.solver.settings` is passed to that solver's constructor. For
`warp_mujoco`, omitted `integrator` and `solver` settings use `implicitfast`
and `newton`, preserving the previous sysID behavior even when the USD authors
different options. Explicit settings override these defaults; YAML `null`
delegates that option to Newton, which uses the USD/model value when available
(except `use_mujoco_contacts` and `update_data_interval`, which reject `null`
as described below).
Other omitted settings use Newton's defaults and USD/model values. Unknown
constructor parameters are errors, so typos or options missing from the installed
Newton version stop the run before dataset loading. Arguments supplied by the
simulation context, such as `model`, are skipped with a warning and recorded in
`run_summary.yaml` as `"NOT SET: <reason>"`. Solver-specific joint, body, and
shape attributes are read from the USD (for example
`newton:mujoco:solreflimit`); author them in the asset or in an override layer
that sublayers it. To support another Newton solver, subclass
`NewtonSolverAdapter` (in `anchor_bench/core/simulation/newton_solvers.py`),
override only the lifecycle steps that differ from the defaults, and add the
class to `NEWTON_SOLVERS`. Solver names and settings are checked before
loading trajectories. Full solver construction follows dataset loading because
its world count depends on the trajectory count; model-dependent constructor
errors are reported then.

MuJoCo requires `use_mujoco_contacts: true` (the default); `false` and `null`
are rejected because the simulation context does not populate external contacts
before each physics substep. `update_data_interval` must be integer `1` (the
default), so measured initial state is synchronized on every episode and state
updates remain correct during CUDA graph replay.

For MuJoCo, `deterministic` accepts `not_guaranteed`, `run_to_run`, or
`gpu_to_gpu` (or their integer enum values `0`, `1`, and `2`). These values are
converted to Warp's determinism enum; `null` uses Warp's current default.

`controller.implementation` selects how candidate gains are applied:

- `native` (default): the solver's joint position drive. Clamp support depends
  on the selected solver.
- `external_implicit`: Newton's implicit external PD actuator. The PD law is
  solved against the coupled joint-space response with gravity, Coriolis and
  passive viscous damping at the current state, and effort is clamped to
  `clamps.effort_limit`. `clamps.velocity_limit` is not applied and configuration
  validation warns about this. USD export authors an infinite
  `newton:velocityLimit` for these joints, overriding any source-asset limit.
  Fitted gains are exported to the same USD drive attributes; consumers that
  use a native drive may behave slightly differently.

The external actuator includes inertia, armature and implicit linear passive
joint damping in its prediction. For substep duration `h`, physical mass matrix
`M` (including armature), damping matrix `D` and gravity/Coriolis bias `b`, it
predicts `v_next = v + h * (M + h*D)^-1 * (effort - b - D*v)`. Newton assembles
this response using a predictor model with effective armature `armature + h*D`;
the physics model's armature and damping arrays are unchanged. The response and
bias read the current passive parameters before every substep, including on
DOFs outside the external actuator group. This matches the smooth linear
damping step of MuJoCo's `implicitfast` integrator; other solver/integrator
schemes can differ.

Dry friction and joint limits remain active in the physics solver but are not
included in the prediction. The implicit effort calculation remains approximate
when those effects are significant. On the pinned MuJoCo implementation,
`mujoco_warp.solve_m` inverts the bare mass matrix and does not include the
implicit damping term. Fitted parameters may compensate for missing effects;
parameter recovery with a complete controller response has not been
established. With mixed native/external groups, the external prediction also
omits the forces from native drives on other DOFs even though inertial coupling
and passive damping are retained. Both controller paths reset target velocity to
zero so source-USD target velocities do not change the fitted PD law.

Passive bias reuses scratch buffers and the response's FK result through a
small adapter to the pinned Newton internals. This adapter must be checked when
updating Newton. Devices without Warp memory pools use eager external stepping.

VBD's native joint drive enforces neither `joint_effort_limit` nor
`joint_velocity_limit`. Configuration validation warns for each VBD/native
joint group because its configured effort and velocity clamps are ignored.
Use `controller.implementation: external_implicit` to clamp effort on VBD;
velocity limits remain unapplied.

`examples/system_identification/so101_vbd.yaml` fits the SO-101 with VBD and
`external_implicit` actuators. It sets `rigid_articulation_solve:
block_sparse_joints`: VBD's default per-body solve diverges on this articulated
arm and ignores revolute armature, which the coupled articulation solve
simulates. Both sparse modes support armature only for revolute joints inside
articulations. During USD template preparation, the runtime rejects nonzero
armature bounds for prismatic or non-articulated joints before fitting or
publishing dataset lineage and artifacts. Trajectories are loaded first to size
the simulation worlds. Pin both armature bounds to zero for these joints; setting
only the initial value to zero still permits unsupported fitted values.

See [Dataset loading](datasets.md) for the Parquet contract and alias behavior.

## Run a custom task

```bash
uv run anchor-bench \
  --config path/to/sysid.yaml \
  --output outputs/my-sysid-run
```

The runtime loads the configured trajectories, evaluates optimizer candidates
in the simulator selected by `simulation.type`, and stops when the optimizer
reaches its iteration or convergence condition.

A Newton simulation context supports one system identification evaluator.
Constructing a second evaluator on the same context raises an error to preserve
its simulation hooks. Reuse the evaluator across optimizer generations.

## Add another simulator

System identification creates the `SimulationContext` registered for
`simulation.type` in `anchor_bench.core.simulation.registry.SIMULATION_CONTEXTS`
and asks it for an evaluator. To support another simulator:

1. Subclass `SimulationContext` and override `create_sysid_evaluator()` to
   return a `PopulationEvaluator` that scores candidates in that simulator.
   Accept the keyword-only `trajectory_count` argument, the number of episodes
   each evaluation replays, and use it to size parallel resources if needed.
2. Optionally override `PopulationEvaluator.export_model()` to write the fitted
   model; the default writes nothing.
3. Optionally override `PopulationEvaluator.run_summary()` to add fields to
   `run_summary.yaml`; the default adds nothing.
4. Add the context class to `SIMULATION_CONTEXTS` and its configuration to the
   `simulation` field of `ActuatorSysIdConfig`.

## Artifacts

In addition to the common `config.yaml` and `.completed` files, a successful
run writes:

| Artifact | Contents |
| --- | --- |
| `best_params.yaml` | Best candidate, position MSE, and result schema metadata. |
| `optimization_log.csv` | Best and population-mean MSE for each generation. |
| `run_summary.yaml` | Timestamp, best MSE, metric name, and generation count. |
| `run_summary.yaml` `solver` | Solver type and requested constructor settings, including adapter defaults. Explicit `null` remains `null`; resolved USD/model values are not recorded. |
| `identified.usda` | USD layer containing the fitted actuator opinions (Newton). |

When MLOps tracking is enabled, the task also reports per-generation metrics
and uploads the finalized directory as the `sysid-output` artifact collection.
