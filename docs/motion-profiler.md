# Select SO101 calibration motions

Run from the repository root with `uv run python -m anchor_bench.tasks.motion_design`.
The command downloads the SO101 50-motion collection at the revision pinned in
the [SO101 SysID example](../examples/system_identification/so101.yaml).
For a local copy, pass `--data-dir /path/to/so101_arm_50motion`.

## Decide what to collect next

The pinned example starts with chirp sweep, low-frequency oscillation,
medium-frequency oscillation, multisine and sinusoidal sweep. This choice
is specific to the profiler. The SysID training example keeps its original inputs.
With `--data-dir`, every local training file contributes to the starting
Fisher matrix by default. To separate existing data from a candidate library,
pass `--baseline` followed by exact training filenames in the same folder.
Held-out data never enter the baseline or candidate pool.

Read `baseline` in `fisher.json` first. Then compare two independent lists
of up to three additions. Each starts from the same sum of measured Fisher
blocks. Within each list, every pick conditions on all earlier picks.

- `recorded_additions` uses the remaining training recordings as evidence.
- `generated_additions` predicts information from the command pack assuming
  ideal tracking. Matching training filenames are skipped. These commands
  supply no direct stiffness information. Joint parameter coupling can still
  reduce estimated stiffness uncertainty indirectly.

Each step maximizes the increase in the sum of joint log determinants
of I + F. For each joint and parameter, the estimated reduction is
`100 × (1 − sqrt(V_after / V_before))` where V is the corresponding diagonal
of the inverse of I + F. The identity keeps singular designs comparable.
These estimates describe regularized uncertainty, not fitted position error.
The strongest reduction identifies one reason to try the motion. Inspect
the complete matrix in joint and parameter order for other effects.
The separate `selected` list is a compact design starting from zero.
An adequate baseline needs no additional motion to meet the Fisher target.

## What the score measures

The profiler uses the five rotary joints and the position drive configured in
the SO101 SysID example. It aligns commands and measured positions on a 50 Hz
grid, excludes gaps over 100 ms and estimates velocity and acceleration from
a centered cubic fit across eleven samples. Both signals must have the same
nonempty experiment ID.

For a joint, let `e = command_q - actual_q`, `v` be measured velocity and
`a` be acceleration. The local torque balance uses the nominal controller
gains and effort limit from the SysID YAML. With the default gains, U is 1
when `abs(40 e - 2 v) < 3.35` and 0 when the drive clips. The model assumes
zero command delay and zero target velocity.

| Fitted parameter | Torque derivative | Default tolerance |
| --- | --- | --- |
| Stiffness | U × e | 1 N·m/rad |
| Controller damping | −U × v | 0.15 N·m·s/rad |
| Dry friction | −tanh(v / 0.02) | 0.05 N·m |
| Viscous friction | −v | 0.15 N·m·s/rad |
| Armature | −a | 0.05 kg·m² |

Each column is scaled by its tolerance and divided by assumed independent
torque noise (0.10 N·m). Row outer products sum to one Fisher block per
joint. Copy [the Fisher settings](../configs/motion_profiler/so101_fisher.yaml)
and use `--fisher-config path/to/settings.yaml` to adjust the noise,
friction smoothing speed, tolerances and stopping target. All must be positive.

Controller damping and viscous friction have identical sensitivities when
the drive stays below the limit. A rank below five gives a score of zero.
The inferred clipping state depends on the nominal gains and signal timing.
The dry friction sign is smoothed. These are local torque approximations.
Newton replay and CMA-ES use a position objective, so validate the fitted
model independently on held-out recordings.

The planner ranks remaining training files by the sum of log determinants of
the five cumulative blocks after adding the candidate and an identity for
regularization. It stops when every unregularized eigenvalue reaches the target
(default 1) or the training pool is exhausted. Held-out motions receive individual scores.
Longer motions contribute more samples. The duration diagnostic divides
the weakest eigenvalue by valid seconds (the number of usable window
centers divided by 50). It uses the same five parameters and does not
affect motion selection. A higher Fisher score does not guarantee a better
CMA-ES fit. The scores describe conditional
precision under the torque model. Use held-out position replay to evaluate
the accuracy of a fitted actuator model.

## Find a run

The CLI stages results before replacing existing run files. Each run keeps its configuration at the root and profiler artifacts in a
dedicated subdirectory. Other analyses can use sibling directories.

```text
outputs/actuator_sys_id/<config-hash>/
├── config.yaml
└── motion_profiler/
    ├── fisher.json
    ├── so101_<config-hash>.pdf
    ├── additional_profiles.csv
    ├── profiles.csv
    └── proposed_motion.csv       (only when additional data are needed)
```

The run directory uses the
same eight-character SHA-256 prefix as other Anchor Bench tasks. The
profiler configuration includes the task name, source, local recording
checksums, motion pack path and checksum, sample interval, drive and Fisher settings, and
optional run label. The pinned Hub revision identifies downloaded data.

- `config.yaml` records the inputs used for the hash.
- `fisher.json` lists the selected files in order, the individual and cumulative
  weakest eigenvalues, joint ranks and correlation matrices, the SysID
  baseline comparison, and whether the design met the precision target.
- `additional_profiles.csv` contains commands for both ranked lists. Recorded
  samples keep their original units. Generated arm commands use radians and
  jaw commands use normalized units. Group by recording and field.
- `profiles.csv` contains the selected recordings' original command samples.
  Group by recording and field, and use the source timestamps in nanoseconds.
  Rotary targets are radians. The jaw is preserved in its source units and is
  excluded from the rotary-joint score.

## Start without recordings or propose a follow-up

From the repo root run `uv run python -m anchor_bench.tasks.motion_design --cold-start`.
An existing empty `--data-dir` also starts with zero measured information. The
default invocation still uses the published recordings.

When the baseline is empty or falls below the precision target, the runner
generates commands from each trajectory in the SO101 motion pack, estimates
their information assuming ideal tracking, and picks the largest cumulative
log-determinant. The pack defines the home posture, amplitudes, timing, and jaw
targets. Pass another compatible 50 Hz SO101 pack with `--proposal-pack` to
test other candidates. The five arm axes must use `rad` and the jaw
must use `normalized`. Incompatible units are rejected before scoring. With ideal tracking, the error is zero. There is
no stiffness information and the cold-start weakest score is always zero.
The ranking still rewards excitation of other parameter directions.

`proposed_motion.csv` contains the suggested command trace with relative times
in nanoseconds. `fisher.json` reports its predicted cumulative weakest
eigenvalue under `proposal`. The measured score stays at zero until recordings
are supplied. To iterate, record the achieved motion in the same Parquet schema
with a unique `so101-sysid-50motion-train-*.parquet` filename and rerun with
`--data-dir`. Proposals are command-based estimates; the CLI performs no physics
or hardware execution.

Identical inputs reuse the same directory and rerun the analysis, replacing
the current CSV and JSON files. Add
`--run-label trial-2` to create a separate hash for another experiment.
Use `--output-root /path/to/runs` to keep the hash under another parent.
Use `--output /path/to/run` to bypass hashing. The profiler writes its files
to `/path/to/run/motion_profiler/` and saves `/path/to/run/config.yaml`.

## Read the generated PDF

The CLI generates `so101_<config-hash>.pdf` locally alongside the CSVs.
Page 2 shows the measured baseline and links to the ranked additions,
command traces, recording scores, Fisher assumptions and joint diagnostics.
Angles are displayed in degrees and time in seconds. Input data and commands
keep their original units. The score is dimensionless. Rates use valid seconds.

The sensitivity heatmaps compare adding each recording separately to the
entire measured baseline. They require a full-rank baseline block and
use its unregularized inverse. Red is below 1% reduction in standard error,
yellow spans 1% through 1.5%, and green is above 1.5%. Held-out rows are
diagnostic only. The sequential recommendations on page 3 instead use
the identity regularization and account for earlier picks.

## Use your own SO101 recordings

Point the CLI at a local directory to bypass Hugging Face. Files stay local.

```bash
uv run python -m anchor_bench.tasks.motion_design \
  --data-dir /path/to/recordings \
  --run-label my-run
```

- Put one experiment per Parquet file directly in the directory. Use
  `so101-sysid-50motion-train-<name>.parquet` for candidates and
  `so101-sysid-50motion-heldout-<name>.parquet` for evaluation. Only
  `so101-sysid-50motion-*.parquet` files are read. A nonempty directory
  with no matches raises an error.
- Supply long-format columns `time_ns` (integer nanoseconds), `experiment`,
  `field`, and `value`. Use one finite value per field and timestamp.
- Include `<joint>/actual_q` and `<joint>/command_q` in radians for
  `rotation`, `pitch`, `elbow`, `wrist_pitch`, and `wrist_roll`. Include
  `jaw/command_q` at every arm command timestamp. The profiler rejects
  missing jaw commands before export. Provide at least eleven consecutive
  usable samples on the common 50 Hz grid. Gaps longer than 100 ms break
  a window. An exact sample after a gap can start the next window.
