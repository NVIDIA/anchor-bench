# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Artifact writing for completed actuator system-identification runs."""

from __future__ import annotations

import csv
import logging
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Mapping, Optional, Sequence

import yaml
from pydantic import JsonValue

from anchor_bench.schema.actuator_sys_id import RefinementConfig
from anchor_bench.tasks.actuator_sys_id.model import (
    Candidate,
    GenerationRecord,
    SysIdResult,
)
from anchor_bench.tasks.actuator_sys_id.refinement import RefinementRound

logger = logging.getLogger(__name__)


def write_stage_comparison(
    output_dir: Path,
    cmaes_parameters: Candidate,
    cmaes_mse: float,
    rounds: Sequence[RefinementRound],
    config: Optional[RefinementConfig],
    export_model: Callable[[Candidate, Path], Optional[Path]],
    *,
    source_mse: Optional[float] = None,
) -> dict[str, JsonValue]:
    """Show each stage's retained calibration result, including skipped stages."""
    rows: list[dict[str, JsonValue]] = []
    lines = [f"{'Stage':<19} {'MSE':>13} {'RMSE':>13}  Result"]
    selected = "cmaes"

    def record(
        stage: str,
        label: str,
        status: str,
        mse: Optional[float] = None,
        parameters: Optional[Candidate] = None,
    ) -> None:
        rmse = math.sqrt(mse) if mse is not None else None
        rows.append(
            {
                "stage": stage,
                "status": status,
                "position_mse": mse,
                "position_rmse": rmse,
            }
        )
        folder = output_dir / "stages" / stage
        if mse is None or rmse is None:
            lines.append(f"{label:<19} {'--':>13} {'--':>13}  {status}")
            # A forced rerun can skip a previously fitted stage.
            if (
                (output_dir / "stage_comparison.csv").is_file()
                and not folder.is_symlink()
                and not folder.parent.is_symlink()
            ):
                for filename in ("best_params.yaml", "identified.usda"):
                    (folder / filename).unlink(missing_ok=True)
            return
        lines.append(f"{label:<19} {mse:13.6g} {rmse:13.6g}  {status}")
        if parameters is None:
            return
        folder.mkdir(parents=True, exist_ok=True)
        _write_parameters(folder / "best_params.yaml", parameters, mse)
        export_model(parameters, folder)

    if source_mse is not None:
        record("source", "Input USD/USDA", "reference", source_mse)
    record("cmaes", "CMA-ES", "global fit", cmaes_mse, cmaes_parameters)
    for stage, label, passes, enabled in (
        ("hybrid", "Hybrid (fixed)", rounds[:1], config is not None),
        (
            "adaptive",
            "Adaptive bounds",
            rounds[1:],
            config is not None and config.adaptive_bounds is not None,
        ),
    ):
        if not enabled:
            record(stage, label, "disabled")
        elif not rounds:
            record(stage, label, "all parameters fixed")
        elif not passes:
            record(stage, label, "no eligible bounds")
        else:
            accepted = sum(row.accepted for row in passes)
            if accepted:
                selected = stage
            status = (
                f"improved ({accepted}/{len(passes)})"
                if accepted
                else "kept previous fit"
            )
            record(stage, label, status, passes[-1].best_mse, passes[-1].parameters)

    for row in rows:
        row["selected"] = row["stage"] == selected
    with (output_dir / "stage_comparison.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    logger.info(
        "Calibration position error (lower is better)\n%s\nSelected stage=%s",
        "\n".join(lines),
        selected,
    )
    return {"selected_stage": selected, "stages": list(rows)}


def _write_parameters(path: Path, parameters: Candidate, mse: float) -> None:
    document = {
        "schema_version": 1,
        "type": "actuator_sys_id_result",
        "metric": "position_mse",
        "best_mse": mse,
        "parameters": parameters,
    }
    path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")


def write_artifacts(
    output_dir: Path,
    *,
    best_parameters: Candidate,
    best_mse: float,
    history: Sequence[GenerationRecord],
    identified_usd_path: Optional[Path] = None,
    summary_fields: Optional[Mapping[str, JsonValue]] = None,
) -> SysIdResult:
    """Write the fitted parameters, log, and resolved run summary."""

    best_parameters_path = output_dir / "best_params.yaml"
    optimization_log_path = output_dir / "optimization_log.csv"
    run_summary_path = output_dir / "run_summary.yaml"

    _write_parameters(best_parameters_path, best_parameters, best_mse)

    with optimization_log_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["generation", "best_mse", "population_mean_mse"])
        for record in history:
            writer.writerow(
                [
                    record.generation,
                    record.best_mse,
                    record.population_mean_mse,
                ]
            )

    summary = {
        "run_timestamp": datetime.now(timezone.utc).isoformat(),
        "metric": "position_mse",
        "best_mse": best_mse,
        "generations": len(history),
    }
    summary.update(summary_fields or {})
    run_summary_path.write_text(
        yaml.safe_dump(summary, sort_keys=False),
        encoding="utf-8",
    )
    return SysIdResult(
        best_parameters=best_parameters,
        best_mse=best_mse,
        generations=len(history),
        output_dir=output_dir,
        best_parameters_path=best_parameters_path,
        optimization_log_path=optimization_log_path,
        run_summary_path=run_summary_path,
        identified_usd_path=identified_usd_path,
    )
