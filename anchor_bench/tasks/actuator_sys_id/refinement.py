# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded least-squares refinement of a fitted actuator parameter vector."""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from io import StringIO
from typing import Callable, Sequence

import numpy as np

from anchor_bench.schema.actuator_sys_id import AdaptiveBoundsConfig, RefinementConfig
from anchor_bench.tasks.actuator_sys_id.model import Candidate
from anchor_bench.tasks.actuator_sys_id.optimizer import FloatArray
from anchor_bench.tasks.actuator_sys_id.parameter_space import ParameterSpace

logger = logging.getLogger(__name__)
Residuals = Callable[[Sequence[Candidate]], FloatArray]


@dataclass(frozen=True)
class BoundChange:
    joint: str
    parameter: str
    side: str
    previous: float
    proposed: float


@dataclass(frozen=True)
class RefinementRound:
    changes: list[BoundChange]
    iterations: int
    trial_mse: float
    accepted: bool
    best_mse: float
    parameters: Candidate


def _expand_bounds(
    space: ParameterSpace, best: Candidate, policy: AdaptiveBoundsConfig
) -> tuple[ParameterSpace, list[BoundChange]]:
    """Expand only the active side of each free scalar, independently per joint."""
    parameters = []
    changes = []
    for p in space.parameters:
        value = best[p.joint][p.name]
        span = p.upper - p.lower
        tolerance = float(policy.tolerance) * span
        lower, upper = p.lower, p.upper
        if span > 0 and value - lower <= tolerance:
            lower *= 1.0 - float(policy.fraction)
            if lower < p.lower:
                changes.append(BoundChange(p.joint, p.name, "lower", p.lower, lower))
        elif span > 0 and upper - value <= tolerance:
            upper *= 1.0 + float(policy.fraction)
            if upper > p.upper:
                changes.append(BoundChange(p.joint, p.name, "upper", p.upper, upper))
        parameters.append(replace(p, lower=lower, upper=upper, initial=value))
    return ParameterSpace(parameters), changes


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
    """Refit within the original box first, then retry at active bounds."""
    if np.array_equal(space.lower, space.upper):
        return []
    policy = config.adaptive_bounds
    rounds = []
    changes: list[BoundChange] = []
    for index in range(1 + (policy.max_rounds if policy else 0)):
        if index and policy:
            space, changes = _expand_bounds(space, best, policy)
            if not changes:
                break
        if changes:
            logger.info(
                "Starting adaptive retry %d with %d bound changes", index, len(changes)
            )
            for change in changes:
                logger.info(
                    "%s %s %s bound %g -> %g",
                    change.joint,
                    change.parameter,
                    change.side,
                    change.previous,
                    change.proposed,
                )
        else:
            logger.info("Starting hybrid refinement with fixed bounds")
        trial, mse, iterations = _solve(space, best, residuals, config)
        accepted = mse < best_mse
        if accepted:
            best, best_mse = trial, mse
        rounds.append(
            RefinementRound(changes, iterations, mse, accepted, best_mse, best)
        )
        logger.info(
            "Least-squares round=%d expanded_bounds=%d accepted=%s best_mse=%g",
            index,
            len(changes),
            accepted,
            best_mse,
        )
        # An optimum at the original boundary can still improve outside it.
        if index and not accepted:
            break
    return rounds
