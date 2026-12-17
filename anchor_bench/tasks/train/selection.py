# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rank saved weights on full validation trajectories before final evaluation."""

from __future__ import annotations

import logging
from math import isfinite
from pathlib import Path

import torch

from anchor_bench.core.artifacts import write_yaml
from anchor_bench.schema.training import TrainingConfig
from anchor_bench.tasks.train.data import ValidationDataset
from anchor_bench.tasks.train.trainer import TrainingResult
from anchor_bench.tasks.train.validator_runner import ValidatorRunner
from anchor_bench.tasks.train.validators import ValidationResult

logger = logging.getLogger(__name__)


@torch.no_grad()
def select_checkpoint(
    result: TrainingResult,
    config: TrainingConfig,
    validation: ValidationDataset,
    output: Path,
    *,
    trial: int | None = None,
) -> ValidationResult:
    """Restore the minimum-RMSE epoch in place, retaining the earlier epoch on ties."""

    checkpoint = config.training.checkpoint
    if checkpoint is None or not validation.sequences:
        raise ValueError(
            "Newton checkpoint selection requires validation data and checkpoints."
        )
    replay = next(
        v for v in config.validation.validators if v.entrypoint == "newton_replay"
    )
    directory = output / "checkpoints"
    if trial is not None:
        directory /= f"trial-{trial:04d}"
    metric = "aggregate/position/rmse"
    model = result.normalization.wrap(result.model)
    best: tuple[float, int, Path, ValidationResult] | None = None
    scores = []
    # Only consider weights written by this run, even on --force reruns.
    last = config.training.epochs
    for epoch in [
        *range(checkpoint.every_n_epochs, last, checkpoint.every_n_epochs),
        last,
    ]:
        path = directory / f"epoch-{epoch:06d}.pt"
        state = torch.load(path, map_location="cpu", weights_only=True)
        result.model.load_state_dict(state["model_state_dict"])
        (report,) = ValidatorRunner.run(
            [replay], model=model, validation_dataset=validation
        )
        score = report.metrics.get(metric)
        if score is None or not isfinite(score):
            raise ValueError(f"Expected a finite {metric} at epoch {epoch}.")
        logger.info("Newton validation epoch=%d position_rmse=%g", epoch, score)
        scores.append({"epoch": epoch, "position_rmse": float(score)})
        if best is None or score < best[0]:
            best = (float(score), epoch, path, report)

    assert best is not None
    score, epoch, path, report = best
    if epoch != last:
        state = torch.load(path, map_location="cpu", weights_only=True)
        result.model.load_state_dict(state["model_state_dict"])
    logger.info("Selected checkpoint epoch=%d position_rmse=%g", epoch, score)
    write_yaml(
        output / "checkpoint_selection.yaml",
        {
            "split": "validation",
            "metric": metric,
            "selected_epoch": epoch,
            "selected_checkpoint": str(path.relative_to(output)),
            "position_rmse": score,
            "candidates": scores,
        },
    )
    return report
