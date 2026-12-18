# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded calibration and warm-start policy tests."""

from __future__ import annotations

import logging

import numpy as np
import pytest
from pydantic import ValidationError

from anchor_bench.schema.actuator_sys_id import AdaptiveBoundsConfig, RefinementConfig
from anchor_bench.tasks.actuator_sys_id.parameter_space import Parameter, ParameterSpace
from anchor_bench.tasks.actuator_sys_id.refinement import _expand_bounds, refine

NAMES: tuple[str, ...] = (
    "stiffness",
    "damping",
    "armature",
    "dry_friction",
    "viscous_friction",
)


def test_each_parameter_expands_only_the_hit_side_per_joint():
    space = ParameterSpace(
        [Parameter(joint, name, 2, 4, 3) for joint in ("a", "b", "c") for name in NAMES]
    )
    best = {
        "a": dict.fromkeys(NAMES, 2.01),
        "b": dict.fromkeys(NAMES, 4.0),
        "c": dict.fromkeys(NAMES, 3.97),
    }
    updated, changes = _expand_bounds(space, best, AdaptiveBoundsConfig())
    assert {(c.joint, c.parameter, c.side) for c in changes} == {
        (joint, name, side)
        for joint, side in (("a", "lower"), ("b", "upper"))
        for name in NAMES
    }
    np.testing.assert_equal(updated.lower, [1] * 5 + [2] * 10)
    np.testing.assert_equal(updated.upper, [4] * 5 + [6] * 5 + [4] * 5)
    np.testing.assert_equal(space.upper, [4] * 15)
    np.testing.assert_equal(updated.initial, [2.01] * 5 + [4] * 5 + [3.97] * 5)


def test_bounded_refinement_finds_outside_target_without_moving_fixed_coordinates():
    space = ParameterSpace(
        [
            Parameter("a", "armature", 2, 4, 3),
            Parameter("a", "stiffness", 2, 4, 3),
            Parameter("b", "damping", 1, 1, 1),
        ]
    )
    start = space.decode(space.initial_normalized)

    def errors(batch):
        assert all(c["b"]["damping"] == 1 for c in batch)
        return np.array(
            [[c["a"]["armature"] - 0.8, c["a"]["stiffness"] - 7] for c in batch]
        ).T

    mse = float(np.mean(errors([start]) ** 2))
    rounds = refine(
        space,
        start,
        mse,
        errors,
        RefinementConfig(adaptive_bounds=AdaptiveBoundsConfig()),
    )
    assert len(rounds) == 3
    assert rounds[0].parameters["a"] == pytest.approx({"armature": 2, "stiffness": 4})
    assert rounds[1].parameters["a"] == pytest.approx({"armature": 1, "stiffness": 6})
    assert rounds[2].parameters["a"] == pytest.approx({"armature": 0.8, "stiffness": 7})
    assert all(row.accepted for row in rounds)
    assert rounds[-1].best_mse < 1e-12
    assert start["a"] == {"armature": 3, "stiffness": 3}
    fixed = refine(space, start, mse, errors, RefinementConfig(adaptive_bounds=None))
    assert fixed == rounds[:1]


def test_retry_limit_and_rejection_preserve_incumbent():
    space = ParameterSpace([Parameter("a", "stiffness", 1, 2, 2)])
    best = space.decode(space.initial_normalized)
    config = RefinementConfig(adaptive_bounds=AdaptiveBoundsConfig(max_rounds=1))

    def residuals(batch):
        return np.array([[c["a"]["stiffness"] - 8 for c in batch]])

    rounds = refine(space, best, 36.0, residuals, config)
    assert len(rounds) == 2
    assert not rounds[0].accepted
    assert rounds[1].parameters["a"]["stiffness"] == pytest.approx(3)
    assert rounds[1].best_mse == pytest.approx(25)
    rounds = refine(
        space,
        best,
        0.0,
        residuals,
        RefinementConfig(adaptive_bounds=AdaptiveBoundsConfig(max_rounds=4)),
    )
    assert len(rounds) == 2
    assert not any(row.accepted for row in rounds)
    assert rounds[-1].best_mse == 0.0
    assert rounds[-1].parameters == best


def test_exact_fit_is_silent_in_quiet_mode(capsys, caplog):
    caplog.set_level(logging.ERROR)
    space = ParameterSpace([Parameter("a", "damping", 0, 1, 0.5)])
    best = space.decode(space.initial_normalized)
    rounds = refine(
        space, best, 0.0, lambda batch: np.zeros((1, len(batch))), RefinementConfig()
    )
    assert len(rounds) == 1 and not rounds[0].accepted
    assert capsys.readouterr() == ("", "")


def test_zero_lower_bound_and_fixed_intervals_stay_put():
    space = ParameterSpace(
        [Parameter("a", "damping", 0, 1, 0), Parameter("b", "stiffness", 2, 2, 2)]
    )
    _, changes = _expand_bounds(
        space, space.decode(space.initial_normalized), AdaptiveBoundsConfig()
    )
    assert changes == []
    fixed = ParameterSpace([space.parameters[1]])
    assert (
        refine(
            fixed,
            fixed.decode(fixed.initial_normalized),
            0,
            lambda _: pytest.fail("fixed"),
            RefinementConfig(),
        )
        == []
    )


@pytest.mark.parametrize(
    "settings",
    [
        {"fraction": 0},
        {"fraction": 1.1},
        {"tolerance": -1},
        {"tolerance": 0.5},
        {"max_rounds": 0},
        {"max_rounds": 9},
        {"fraction": float("inf")},
    ],
)
def test_invalid_policy(settings):
    with pytest.raises(ValidationError):
        AdaptiveBoundsConfig.model_validate(settings)


@pytest.mark.parametrize(
    "value,exception",
    [
        (np.array([[np.nan]]), RuntimeError),
        (np.zeros(1), ValueError),
        (np.zeros((2, 2)), ValueError),
    ],
)
def test_invalid_residuals_fail_loudly(value, exception):
    space = ParameterSpace([Parameter("a", "damping", 0, 1, 0)])
    with pytest.raises(exception, match="residual"):
        refine(
            space,
            space.decode(space.initial_normalized),
            1.0,
            lambda _: value,
            RefinementConfig(),
        )
