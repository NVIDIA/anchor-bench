# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Actuator system-identification task orchestration."""

from __future__ import annotations

import logging
from dataclasses import asdict
from pathlib import Path

from anchor_bench.core.simulation.registry import create_simulation_context
from anchor_bench.errors import AnchorBenchError
from anchor_bench.logging_utils import should_log_progress
from anchor_bench.mlops import get_active_run
from anchor_bench.schema.actuator_sys_id import ActuatorSysIdConfig
from anchor_bench.tasks.actuator_sys_id.artifacts import (
    write_artifacts,
    write_stage_comparison,
)
from anchor_bench.tasks.actuator_sys_id.dataset import load_trajectories
from anchor_bench.tasks.actuator_sys_id.model import GenerationRecord
from anchor_bench.tasks.actuator_sys_id.objective import ActuatorSysIdObjective
from anchor_bench.tasks.actuator_sys_id.optimizer import create_optimizer
from anchor_bench.tasks.actuator_sys_id.parameter_space import create_parameter_space
from anchor_bench.tasks.actuator_sys_id.refinement import refine
from anchor_bench.tasks.base_task import BaseTask

logger = logging.getLogger(__name__)


class ActuatorSysIdTask(BaseTask[ActuatorSysIdConfig]):
    """Fit actuator parameters by replaying recorded commands in simulation."""

    def validate_output_preflight(
        self, output: Path, *, force: bool = False, resume: bool = False
    ) -> None:
        super().validate_output_preflight(output, force=force, resume=resume)
        source = Path(self.config.simulation.usd_path).expanduser().resolve()
        for folder in ("", "stages/cmaes", "stages/hybrid", "stages/adaptive"):
            target = output / folder / "identified.usda"
            if target.resolve() == source or (
                target.is_file() and source.is_file() and target.samefile(source)
            ):
                raise AnchorBenchError(
                    f"Run output {target} conflicts with the source USD. "
                    "Choose a different --output directory."
                )

    def run(self, output_directory: Path) -> Path:
        self.validate_output_preflight(output_directory)
        mlops_run = get_active_run()
        joint_names = [
            joint for group in self.config.joint_parameters for joint in group.names
        ]
        parameter_space = create_parameter_space(self.config)
        context = create_simulation_context(
            self.config.simulation.type,
            self.config.simulation.usd_path,
            fixed_base=True,
        )
        evaluator = context.create_sysid_evaluator(self.config, parameter_space)
        # Validate and construct the runtime before dataset downloads or uploads.
        trajectories = load_trajectories(
            self.config.dataset,
            joint_names=joint_names,
            dataset_tracker=mlops_run,
            upload_dataset=(
                self.config.mlops.upload_dataset if self.config.mlops else False
            ),
        )
        logger.info("Scoring the unmodified input model")
        source_mse = evaluator.source_mse(trajectories)
        optimizer = create_optimizer(self.config, parameter_space)
        objective = ActuatorSysIdObjective(
            parameter_space,
            evaluator,
            trajectories,
        )
        history: list[GenerationRecord] = []

        refinement = self.config.optimizer.refinement
        logger.info("Starting CMA-ES on %d calibration trajectories", len(trajectories))
        if refinement is not None and refinement.adaptive_bounds is not None:
            logger.info(
                "Adaptive bounds enabled. Search limits may expand after fixed-bound refinement."
            )
        while not optimizer.converged:
            step = optimizer.step(objective)
            history.append(
                GenerationRecord(
                    generation=step.iteration,
                    best_mse=step.best_score,
                    population_mean_mse=step.mean_score,
                )
            )
            # The optimizer iteration is the shared monotonic step for all
            # convergence curves reported by this task.
            if mlops_run is not None:
                mlops_run.log_metrics(
                    {
                        "optimization/best_mse": step.best_score,
                        "optimization/iteration_best_mse": (step.iteration_best_score),
                        "optimization/population_mean_mse": step.mean_score,
                    },
                    step=step.iteration,
                )
            self._log_optimization_step(
                step.iteration + 1,
                int(self.config.optimizer.max_iterations),
                step.best_score,
                step.mean_score,
                completed=step.converged,
            )

        best_parameters = parameter_space.decode(optimizer.best_candidate)
        best_mse = optimizer.best_score
        summary = evaluator.run_summary()
        cmaes_parameters = best_parameters
        rounds = []
        if refinement is not None:
            rounds = refine(
                parameter_space,
                best_parameters,
                best_mse,
                lambda population: evaluator.residuals(population, trajectories),
                refinement,
            )
            summary["cmaes_best_mse"] = best_mse
            summary["refinement"] = [asdict(row) for row in rounds]
            for index, row in enumerate(rounds, start=len(history)):
                best_parameters, best_mse = row.parameters, row.best_mse
                if mlops_run is not None:
                    mlops_run.log_metrics(
                        {
                            "optimization/best_mse": best_mse,
                            "refinement/trial_mse": row.trial_mse,
                        },
                        step=index,
                    )
        summary.update(
            write_stage_comparison(
                output_directory,
                cmaes_parameters,
                optimizer.best_score,
                rounds,
                refinement,
                evaluator.export_model,
                source_mse=source_mse,
            )
        )
        write_artifacts(
            output_directory,
            best_parameters=best_parameters,
            best_mse=best_mse,
            history=history,
            identified_usd_path=evaluator.export_model(
                best_parameters, output_directory
            ),
            summary_fields=summary,
        )
        # Upload only after every SysID output file is finalized. TaskRunner
        # separately owns the completion marker and tracked-run status.
        if mlops_run is not None:
            mlops_run.log_artifact(
                output_directory,
                collection="sysid-output",
                artifact_type="actuator-sysid",
            )
        logger.info(
            "Wrote system-identification artifacts output=%s best_mse=%g",
            output_directory,
            best_mse,
        )
        return output_directory

    @staticmethod
    def _log_optimization_step(
        current: int,
        total: int,
        best_mse: float,
        mean_mse: float,
        *,
        completed: bool,
    ) -> None:
        """Report every generation at DEBUG and rate-limited progress at INFO."""

        arguments = (current, total, best_mse, mean_mse)
        log = (
            logger.info
            if completed or should_log_progress(current, total)
            else logger.debug
        )
        log(
            "System identification generation=%d/%d best_mse=%g mean_mse=%g",
            *arguments,
        )
