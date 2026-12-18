# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded calibration and warm-start policy tests."""

from __future__ import annotations

import logging

import numpy as np
import pytest

from anchor_bench.schema.actuator_sys_id import RefinementConfig
from anchor_bench.tasks.actuator_sys_id.parameter_space import Parameter, ParameterSpace
from anchor_bench.tasks.actuator_sys_id.refinement import refine


def test_exact_fit_is_silent_in_quiet_mode(capsys, caplog):
    caplog.set_level(logging.ERROR)
    space = ParameterSpace([Parameter("a", "damping", 0, 1, 0.5)])
    best = space.decode(space.initial_normalized)
    rounds = refine(
        space, best, 0.0, lambda batch: np.zeros((1, len(batch))), RefinementConfig()
    )
    assert len(rounds) == 1 and not rounds[0].accepted
    assert capsys.readouterr() == ("", "")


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
