# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded least-squares refinement of a fitted actuator parameter vector."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from io import StringIO
from typing import Callable, Sequence

import numpy as np

from anchor_bench.schema.actuator_sys_id import RefinementConfig
from anchor_bench.tasks.actuator_sys_id.model import Candidate
from anchor_bench.tasks.actuator_sys_id.optimizer import FloatArray
from anchor_bench.tasks.actuator_sys_id.parameter_space import ParameterSpace

logger = logging.getLogger(__name__)
Residuals = Callable[[Sequence[Candidate]], FloatArray]


@dataclass(frozen=True)
class RefinementRound:
    iterations: int
    trial_mse: float
    accepted: bool
    best_mse: float
    parameters: Candidate


def _solve(
    space: ParameterSpace,
    start: Candidate,
    residuals: Residuals,
    config: RefinementConfig,
) -> tuple[Candidate, float, int]:
    from mujoco import minimize

    # Exclude fixed parameters from the finite-difference Jacobian.
    free = space.upper > space.lower
    initial = np.array([start[p.joint][p.name] for p in space.parameters])
    x0 = (space.normalize(initial)[free] + 1.0) / 2.0

    def decode(x: FloatArray) -> list[Candidate]:
        points = np.asarray(x).reshape(len(x0), -1).T
        population = np.zeros((len(points), space.dimension))
        population[:, free] = np.clip(2.0 * points - 1.0, -1.0, 1.0)
        return space.decode_population(population)

    def errors(x: FloatArray) -> FloatArray:
        candidates = decode(x)
        values = np.asarray(residuals(candidates), dtype=np.float64)
        if values.ndim != 2 or not len(values) or values.shape[1] != len(candidates):
            raise ValueError(
                "expected a non-empty residual matrix with one column per candidate"
            )
        if not np.isfinite(values).all():
            raise RuntimeError("non-finite position residual")
        return values

    diagnostics = StringIO()
    solution, trace = minimize.least_squares(
        x0=x0,
        residual=errors,
        bounds=(np.zeros_like(x0), np.ones_like(x0)),
        eps=float(config.finite_difference_step),
        xtol=float(config.step_tolerance),
        gtol=1e-6,
        mu_factor=5.0,
        x_scale="jac",
        max_iter=config.max_iterations,
        verbose=minimize.Verbosity.SILENT,
        output=diagnostics,
    )
    if diagnostics.tell():
        logger.debug("%s", diagnostics.getvalue().strip())
    mse = float(np.mean(np.square(errors(solution))))
    return decode(solution)[0], mse, len(trace) - 1


def refine(
    space: ParameterSpace,
    best: Candidate,
    best_mse: float,
    residuals: Residuals,
    config: RefinementConfig,
) -> list[RefinementRound]:
    """Retain the lower calibration error after a bounded least-squares pass."""
    if np.array_equal(space.lower, space.upper):
        return []
    logger.info("Starting hybrid refinement with fixed bounds")
    trial, mse, iterations = _solve(space, best, residuals, config)
    accepted = mse < best_mse
    if accepted:
        best, best_mse = trial, mse
    return [RefinementRound(iterations, mse, accepted, best_mse, best)]
