# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Objective that scores normalized actuator candidates."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
from pydantic import JsonValue

from anchor_bench.tasks.actuator_sys_id.model import Candidate, Trajectory
from anchor_bench.tasks.actuator_sys_id.optimizer import FloatArray
from anchor_bench.tasks.actuator_sys_id.parameter_space import ParameterSpace


class PopulationEvaluator(ABC):
    """Score decoded actuator candidates against recorded trajectories."""

    @abstractmethod
    def evaluate(
        self,
        population: Sequence[Candidate],
        trajectories: Sequence[Trajectory],
    ) -> FloatArray: ...

    def source_mse(self, trajectories: Sequence[Trajectory]) -> Optional[float]:
        """Score the unmodified input model when supported by the simulator."""
        return None

    def residuals(
        self,
        population: Sequence[Candidate],
        trajectories: Sequence[Trajectory],
    ) -> FloatArray:
        """Return signed position errors, with one column per candidate."""
        raise NotImplementedError(
            "this simulator does not support least-squares refinement"
        )

    def export_model(self, best: Candidate, output_dir: Path) -> Optional[Path]:
        """Write the fitted simulator model, if the simulator supports it."""
        return None

    def run_summary(self) -> Dict[str, JsonValue]:
        """Return extra run-summary fields describing the simulation used."""
        return {}


class ActuatorSysIdObjective:
    """Decode optimizer vectors and return trajectory errors."""

    def __init__(
        self,
        parameter_space: ParameterSpace,
        evaluator: PopulationEvaluator,
        trajectories: Sequence[Trajectory],
    ) -> None:
        if not trajectories:
            raise ValueError("system identification requires trajectories")
        self._parameter_space = parameter_space
        self._evaluator = evaluator
        self._trajectories = tuple(trajectories)

    def evaluate(self, population: FloatArray) -> FloatArray:
        candidates = self._parameter_space.decode_population(population)
        return np.asarray(
            self._evaluator.evaluate(candidates, self._trajectories),
            dtype=np.float64,
        )
