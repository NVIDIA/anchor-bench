# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Local torque-balance information for the SO101 position drive."""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, PositiveFloat

from anchor_bench.schema.actuator_sys_id import ActuatorSysIdConfig

DT_NS = 20_000_000
JOINTS = ("rotation", "pitch", "elbow", "wrist_pitch", "wrist_roll")
DEFAULT_FISHER = Path("configs/motion_profiler/so101_fisher.yaml")
SYSID = Path("examples/system_identification/so101.yaml")


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, frozen=True)


class Tolerances(Settings):
    stiffness: PositiveFloat
    damping: PositiveFloat
    dry_friction: PositiveFloat
    viscous_friction: PositiveFloat
    armature: PositiveFloat


class Fisher(Settings):
    noise_nm: PositiveFloat
    friction_speed_rad_s: PositiveFloat
    target: PositiveFloat
    tolerances: Tolerances


class Design(Settings):
    fisher: Fisher
    stiffness: PositiveFloat
    damping: PositiveFloat
    effort_limit: PositiveFloat
    baseline: list[str]


def load_design(path=DEFAULT_FISHER):
    config = ActuatorSysIdConfig.model_validate(yaml.safe_load(SYSID.read_text()))
    (group,) = config.joint_parameters
    controller = group.controller
    if (
        config.simulation.control_freq != 50
        or controller.delay_duration_ms
        or not set(JOINTS).issubset({j.lower() for j in group.names})
    ):
        raise ValueError("Expected the 50 Hz zero-delay SO101 position drive")

    return Design.model_validate(
        {
            "fisher": yaml.safe_load(path.read_text()),
            "stiffness": controller.stiffness.initial,
            "damping": controller.damping.initial,
            "effort_limit": controller.clamps.effort_limit,
            "baseline": [
                f"so101-sysid-50motion-train-{motion}.parquet"
                for motion in (
                    "chirp-sweep",
                    "oscillation-low-freq",
                    "oscillation-med-freq",
                    "multisine",
                    "sinusoidal-sweep",
                )
            ],
        }
    )


@dataclass
class Excitation:
    """Additional diagnostics pooled over valid window centers per joint."""

    samples: int = 0
    clipped: np.ndarray = field(
        default_factory=lambda: np.zeros(len(JOINTS), dtype=np.int64)
    )
    reduced: np.ndarray = field(default_factory=lambda: np.zeros((len(JOINTS), 4, 4)))


def sensitivities(error, speed, acceleration, design, *, stats=None):
    """Derivative of clipped PD effort minus passive losses and rotor inertia."""
    active = (
        np.abs(design.stiffness * error - design.damping * speed) < design.effort_limit
    )
    rows = np.stack(
        [
            active * error,
            -speed * active,
            -np.tanh(speed / design.fisher.friction_speed_rad_s),
            -speed,
            -acceleration,
        ],
        axis=-1,
    )

    if stats is not None:
        stats.samples += len(active)
        stats.clipped += (~active).sum(axis=0)
        # Below the effort limit both damping columns are -speed. Use one
        # column for their sum, in units of the controller damping tolerance.
        tol = design.fisher.tolerances
        scale = np.array([tol.stiffness, tol.damping, tol.dry_friction, tol.armature])
        reduced = (
            rows[:, :, [0, 1, 2, 4]]
            * active[:, :, None]
            * scale
            / design.fisher.noise_nm
        )
        stats.reduced += np.einsum("tji,tjk->jik", reduced, reduced)
    return rows


def position_information(q, commands, design, *, stats=None):
    t = np.arange(-5, 6) * DT_NS * 1e-9
    weights = np.linalg.pinv(np.vander(t, 4, increasing=True))
    windows = np.lib.stride_tricks.sliding_window_view(q, 11, axis=0)
    coeff = windows @ weights[:3].T
    _, speed, half_acc = np.moveaxis(coeff, -1, 0)
    # Use synchronous raw positions for tracking error, avoiding artificial error
    # from smoothing just one of the two signals.
    rows = sensitivities((commands - q)[5:-5], speed, 2 * half_acc, design, stats=stats)
    scaled = (
        rows
        * np.array(list(design.fisher.tolerances.model_dump().values()))
        / design.fisher.noise_nm
    )
    return np.einsum("tji,tjk->jik", scaled, scaled)


def weakest(blocks):
    if np.any(np.linalg.matrix_rank(blocks) < blocks.shape[-1]):
        return 0.0
    return max(0.0, float(np.linalg.eigvalsh(blocks).min()))


def diagnostics(blocks, *, target=1.0, recordings=()):
    pooled = Excitation()
    for stats in recordings:
        pooled.samples += stats.samples
        pooled.clipped += stats.clipped
        pooled.reduced += stats.reduced
    result = {}
    for i, (name, block) in enumerate(zip(JOINTS, blocks)):
        rank = int(np.linalg.matrix_rank(block))
        covariance = np.linalg.inv(block) if rank == 5 else None
        matrix = covariance if covariance is not None else block
        norms = np.sqrt(np.maximum(0, np.diag(matrix)))
        scale = np.outer(norms, norms)
        corr = np.divide(matrix, scale, out=np.zeros_like(matrix), where=scale > 0)
        eigenvalues = np.linalg.eigvalsh(block)
        result[name] = {
            "identifiable_score": float(eigenvalues[-rank]) if rank else None,
            "coupling_warning": rank < 5
            or bool(np.any(np.abs(np.triu(corr, 1)) >= 0.95)),
            "rank": rank,
            "effective_rank": min(rank, int(np.count_nonzero(eigenvalues >= target))),
            "combined_damping_score": weakest(pooled.reduced[i])
            if pooled.samples
            else None,
            "samples": pooled.samples,
            "clipped_samples": int(pooled.clipped[i]),
            "saturation_percent": float(100 * pooled.clipped[i] / pooled.samples)
            if pooled.samples
            else None,
            "damping_correlation": float(corr[1, 3])
            if covariance is not None
            else None,
            "min_eigenvalue": weakest(block),
            "kind": "parameter correlation" if rank == 5 else "sensitivity cosine",
            "matrix": [
                [float(c) if d > 0 else None for c, d in zip(row, den)]
                for row, den in zip(corr, scale)
            ],
        }
    return result
