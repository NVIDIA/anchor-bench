# Training actuator models

Anchor Bench's `training` task prepares mapped time-series data, trains a
recurrent actuator model, and validates the result. The maintained G1 right-arm
workflow provides two complete configurations:

- residual-torque training with identified actuator parameters;
- autoregressive full-torque training.

The configurations live under [`examples/training/`](../examples/training/).
Their reusable physics assets live under
[`assets/robots/g1/`](../assets/robots/g1/), and the integration tests consume
the same examples rather than maintaining separate copies.

The example pins the corrected Anchor-Lab `g1_29dof_tri_hand_closed.usd`
asset at revision `50881f268b6600251df6f2011cfaa5a392fb96eb` and verifies its checksum
before replay.

A CUDA-capable GPU is required for training and Newton replay. Run all commands
from the repository root.

## Prepare the environment

Install the development dependencies. Newton's simulation components and the
Hugging Face client are included in the default installation:

```bash
uv sync --extra dev
```

The configurations select all 15 original G1 Parquet files from a pinned
Anchor-Lab revision. The first run downloads them into the Hugging Face cache;
later runs reuse those bytes. Anchor Bench maps their raw joint and feature
names without rewriting the source files.

## Train the models

The two examples can run concurrently with one GPU assigned to each model.

Residual-torque model:

```bash
CUDA_VISIBLE_DEVICES=0 uv run anchor-bench \
  --force \
  --config examples/training/g1_arm_residual.yaml \
  --output outputs/g1_arm_residual
```

Autoregressive full-torque model:

```bash
CUDA_VISIBLE_DEVICES=1 uv run anchor-bench \
  --force \
  --config examples/training/g1_arm_full_torque.yaml \
  --output outputs/g1_arm_full_torque
```

Both configurations train for 50 epochs and save checkpoints every 10 epochs.
Newton replays each checkpoint on the same three validation experiments within
a run. The examples use different seeds, so their validation sets can differ.
Contact generation is disabled for these fixed-base arm motions.

The full-torque model is autoregressive and therefore takes substantially
longer than the residual model.

## Train with torque and position error

The residual example uses the following settings. The full-torque example
keeps its own Huber delta.

```yaml
training:
  loss:
    type: torque_position
    delta: 1.0
    horizon_s: 0.1
    position_weight: 1.0
  checkpoint:
    every_n_epochs: 10
    select_by: newton_position_rmse
```

The training and validation losses in `history.yaml` are
`Huber(predicted_torque, target_torque) + position_weight * mean((q_forecast - q_measured)²)`.
Huber uses the configured output normalization. The forecast uses physical
effort and measures position in radians for revolute joints. The weight is a
tunable scale. Keep the same validation motions when comparing settings.
To train on torque alone, use `loss: {type: huber, delta: 1.0}` with the
desired delta. Replay selection works with either loss.

The forecast starts at each measured position and velocity with a complete
horizon left in the training window. At 500 Hz, 100 ms spans 50 intervals.
The horizon must be an integer multiple of the dataset timestep and shorter
than the sequence length in samples. The forecast uses the following
short-window approximation.

1. Read the mapped joints' inertia matrix and bias forces from the Newton
   model's MuJoCo representation along the recorded trajectory. Other joints
   stay at their default positions with zero velocity.
2. Convert predicted effort to physical units, add the USD PD drive for
   residual outputs, and subtract bias, dry friction and viscous damping.
3. Integrate the net effort with trapezoidal weights proportional to time
   remaining. Apply the inverse joint inertia at the midpoint, then add the
   resulting displacement to the initial position plus initial velocity
   times the horizon.

Gradients flow through the predicted efforts. The dynamics and measured
states stay fixed during this calculation. This approximation assumes free
motion without contacts. Each output joint needs `actual_q` and `actual_dq`
inputs. A `torque_residual` output also needs `position_error`.

## Choose weights by Newton replay

With `select_by: newton_position_rmse`, the training task scores each saved
interval and the final epoch using the configured `newton_replay` validator.
It runs closed-loop simulation on complete validation experiments with the
model in physical units. The lowest `aggregate/position/rmse` wins, with ties
going to the earliest epoch. This metric pools all replayed joint samples.
The task exports the selected weights in `model.pt` and records each score,
the winning epoch and checkpoint path in `checkpoint_selection.yaml`.
Omit `select_by` to export the last epoch. With Optuna, trial ranking still
uses final validation loss, then replay selects among the winning trial's
checkpoints.

The examples reserve 20% of experiments for validation. Their
`validation.yaml` reports performance on the same motions used for selection.
For an independent final evaluation, replace `training.validation_ratio`
with `training.split`, naming disjoint `validation_experiments` and
`test_experiments`. Only the selected model is evaluated on the test motions,
and those scores go in `test.yaml`. Keep both held-out groups out of any
upstream SysID fit. Check `splits.yaml` for the actual experiment names.

### CUDA execution optimizations

Autoregressive training captures a fixed-size optimizer step in a CUDA graph
after one eager warm-up batch. Full batches replay that graph, while a final
smaller batch continues through the eager path. Feedback column indices and
normalization tensors are also created once on the training device.

Training and validation batches are staged on the GPU when their combined size
is at most 512 MiB and at most 10 percent of currently available device memory.
Larger datasets remain streamed from the CPU, avoiding an unbounded GPU-memory
commitment.

## Run the integration tests

To execute dataset acquisition, training, and Newton replay through pytest:

```bash
uv run pytest -m integration tests/integration/g1 -v
```

The integration tests load the distributed configurations and override only
the epoch count and checkpoint interval to keep the test run bounded.
