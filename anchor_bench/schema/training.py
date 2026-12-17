# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pydantic models for general network-training configurations."""

from __future__ import annotations

import math
from typing import Annotated, Any, Dict, List, Literal, Optional, Union

from pydantic import (
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    field_validator,
    model_validator,
)
from typing_extensions import TypeAlias

from anchor_bench.schema.base import BaseConfig, StrictBaseModel
from anchor_bench.schema.dataset import ParquetDatasetConfig
from anchor_bench.schema.mlops import MLOpsConfig

JsonNumber: TypeAlias = Union[StrictInt, StrictFloat]
CategoricalValue: TypeAlias = Union[
    StrictBool,
    StrictInt,
    StrictFloat,
    StrictStr,
]
NonEmptyString: TypeAlias = Annotated[str, Field(min_length=1)]
PositiveInteger: TypeAlias = Annotated[StrictInt, Field(ge=1)]
NonNegativeInteger: TypeAlias = Annotated[StrictInt, Field(ge=0)]
PositiveNumber: TypeAlias = Annotated[JsonNumber, Field(gt=0.0)]
NonNegativeNumber: TypeAlias = Annotated[JsonNumber, Field(ge=0.0)]
SearchParameterName: TypeAlias = Annotated[
    str,
    Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)+$"),
]


def _duplicate_values(values: List[CategoricalValue]) -> bool:
    """Return whether JSON-compatible scalar values contain a duplicate."""

    seen = set()
    for value in values:
        if isinstance(value, bool):
            key = ("boolean", value)
        elif isinstance(value, (int, float)):
            key = ("number", value)
        else:
            key = ("string", value)

        if key in seen:
            return True
        seen.add(key)

    return False


class SimulationConfig(StrictBaseModel):
    fixed_base: StrictBool = False
    backend: Literal["newton"] = "newton"
    usd_path: NonEmptyString


class NetworkMappingConfig(StrictBaseModel):
    inputs: Annotated[List[NonEmptyString], Field(min_length=1)]
    outputs: Annotated[List[NonEmptyString], Field(min_length=1)]

    @field_validator("inputs", "outputs")
    @classmethod
    def joint_names_must_be_unique(cls, names: List[str]) -> List[str]:
        if len(names) != len(set(names)):
            raise ValueError("joint names must be unique")
        return names


class ModelOutputConfig(StrictBaseModel):
    activation: Literal["identity", "tanh", "sigmoid", "relu", "gelu", "silu"]
    scale: PositiveNumber


class GruModelConfig(StrictBaseModel):
    """Architecture-specific configuration for a GRU network."""

    type: Literal["gru"]
    hidden_size: PositiveInteger
    num_layers: PositiveInteger
    dropout: Annotated[JsonNumber, Field(ge=0.0, le=1.0)]
    output: ModelOutputConfig


ModelConfig: TypeAlias = GruModelConfig


class SequenceConfig(StrictBaseModel):
    length: PositiveInteger


class AdamwOptimizerConfig(StrictBaseModel):
    type: Literal["adamw"]
    learning_rate: PositiveNumber
    weight_decay: NonNegativeNumber


OptimizerConfig: TypeAlias = AdamwOptimizerConfig


class MseLossConfig(StrictBaseModel):
    type: Literal["mse"]


class MaeLossConfig(StrictBaseModel):
    type: Literal["mae"]


class HuberLossConfig(StrictBaseModel):
    type: Literal["huber"]
    delta: PositiveNumber


class TorquePositionLossConfig(StrictBaseModel):
    """Combine torque Huber loss with a short-window position forecast."""

    type: Literal["torque_position"]
    delta: PositiveNumber
    position_weight: PositiveNumber
    horizon_s: PositiveNumber


LossConfig: TypeAlias = Annotated[
    Union[MseLossConfig, MaeLossConfig, HuberLossConfig, TorquePositionLossConfig],
    Field(discriminator="type"),
]


class GradientConfig(StrictBaseModel):
    clip_norm: PositiveNumber


class AugmentationConfig(StrictBaseModel):
    input_noise_std: NonNegativeNumber


class CheckpointConfig(StrictBaseModel):
    every_n_epochs: PositiveInteger
    select_by: Optional[Literal["newton_position_rmse"]] = None


class NormalizationConfig(StrictBaseModel):
    """Select normalization independently for model inputs and outputs."""

    inputs: Literal["none", "standard"] = "standard"
    outputs: Literal["none", "standard"] = "standard"


class FeedbackConfig(StrictBaseModel):
    """Feed one predicted output feature into a later input timestep."""

    input: NonEmptyString
    output: NonEmptyString
    initial_value: JsonNumber = 0.0


class TrainingSplitConfig(StrictBaseModel):
    """Select disjoint experiments for checkpoint selection and final testing."""

    validation_experiments: Annotated[List[NonEmptyString], Field(min_length=1)]
    test_experiments: Annotated[List[NonEmptyString], Field(min_length=1)]

    @field_validator("validation_experiments", "test_experiments")
    @classmethod
    def experiments_must_be_unique(cls, names: List[str]) -> List[str]:
        if len(names) != len(set(names)):
            raise ValueError("experiment names must be unique")
        return names

    @model_validator(mode="after")
    def experiment_sets_must_be_disjoint(self) -> TrainingSplitConfig:
        overlap = set(self.validation_experiments) & set(self.test_experiments)
        if overlap:
            raise ValueError(
                "validation_experiments and test_experiments must be disjoint"
            )
        return self


class TrainingParametersConfig(StrictBaseModel):
    """Settings shared by all supported network architectures."""

    epochs: PositiveInteger
    batch_size: PositiveInteger
    seed: NonNegativeInteger
    validation_ratio: Optional[Annotated[JsonNumber, Field(ge=0.0, lt=1.0)]] = None
    split: Optional[TrainingSplitConfig] = None
    sequence: SequenceConfig
    optimizer: OptimizerConfig
    loss: LossConfig
    gradient: GradientConfig
    augmentation: AugmentationConfig
    normalization: NormalizationConfig = Field(default_factory=NormalizationConfig)
    feedback: Optional[FeedbackConfig] = None
    checkpoint: Optional[CheckpointConfig] = None

    @model_validator(mode="after")
    def reject_explicit_null_fields(self) -> TrainingParametersConfig:
        for field_name in ("feedback", "checkpoint", "validation_ratio", "split"):
            if (
                field_name in self.model_fields_set
                and getattr(self, field_name) is None
            ):
                raise ValueError(f"{field_name} cannot be null")
        if (self.validation_ratio is None) == (self.split is None):
            raise ValueError("exactly one of validation_ratio or split is required")
        return self


class SearchObjectiveConfig(StrictBaseModel):
    metric: NonEmptyString
    direction: Literal["minimize", "maximize"]


class CategoricalSearchParameter(StrictBaseModel):
    data_type: Literal["categorical"]
    values: Annotated[List[CategoricalValue], Field(min_length=1)]

    @field_validator("values")
    @classmethod
    def values_must_be_unique(
        cls, values: List[CategoricalValue]
    ) -> List[CategoricalValue]:
        if _duplicate_values(values):
            raise ValueError("categorical search values must be unique")
        return values


class IntegerSearchParameter(StrictBaseModel):
    data_type: Literal["integer"]
    min: StrictInt
    max: StrictInt
    step: Optional[Annotated[StrictInt, Field(ge=1)]] = None
    scale: Literal["linear", "log"]

    @model_validator(mode="after")
    def reject_explicit_null_step(self) -> IntegerSearchParameter:
        if "step" in self.model_fields_set and self.step is None:
            raise ValueError("step must be an integer when provided")
        return self

    @model_validator(mode="after")
    def validate_range(self) -> IntegerSearchParameter:
        if self.min > self.max:
            raise ValueError("min must be less than or equal to max")
        if self.scale == "log" and self.min < 1:
            raise ValueError("min must be at least 1 when scale is 'log'")
        if self.scale == "log" and self.step not in (None, 1):
            raise ValueError("step must be 1 when scale is 'log'")
        return self


class FloatSearchParameter(StrictBaseModel):
    data_type: Literal["float"]
    min: JsonNumber
    max: JsonNumber
    step: Optional[PositiveNumber] = None
    scale: Literal["linear", "log"]

    @model_validator(mode="after")
    def reject_explicit_null_step(self) -> FloatSearchParameter:
        if "step" in self.model_fields_set and self.step is None:
            raise ValueError("step must be a number when provided")
        return self

    @model_validator(mode="after")
    def validate_range(self) -> FloatSearchParameter:
        if self.min > self.max:
            raise ValueError("min must be less than or equal to max")
        if self.scale == "log" and self.min <= 0:
            raise ValueError("min must be greater than 0 when scale is 'log'")
        if self.scale == "log" and self.step is not None:
            raise ValueError("step must be omitted when scale is 'log'")
        return self


SearchParameter: TypeAlias = Annotated[
    Union[
        CategoricalSearchParameter,
        IntegerSearchParameter,
        FloatSearchParameter,
    ],
    Field(discriminator="data_type"),
]


class SearchConfig(StrictBaseModel):
    schema_version: Literal[1]
    method: Literal["optuna"]
    trials: PositiveInteger
    objective: SearchObjectiveConfig
    search_space: Annotated[
        Dict[SearchParameterName, SearchParameter],
        Field(min_length=1),
    ]


class TrainingValidatorConfig(StrictBaseModel):
    name: NonEmptyString
    type: Literal["offline", "simulation"]
    entrypoint: NonEmptyString
    config: Dict[str, Any] = Field(default_factory=dict)


class TrainingValidationConfig(StrictBaseModel):
    validators: Annotated[List[TrainingValidatorConfig], Field(min_length=1)]


class TrainingConfig(BaseConfig):
    """Top-level configuration for the architecture-agnostic training pipeline."""

    type: Literal["training"]  # pyright: ignore[reportIncompatibleVariableOverride]
    description: Optional[str] = None
    tags: Optional[List[str]] = None
    mlops: Optional[MLOpsConfig] = Field(
        default=None,
        description="Optional experiment-tracking configuration for this task.",
    )
    dataset: ParquetDatasetConfig
    simulation: SimulationConfig
    input_features: Annotated[
        Dict[str, Optional[NonEmptyString]],
        Field(min_length=1),
    ]
    output_features: Annotated[
        Dict[str, Optional[NonEmptyString]],
        Field(min_length=1),
    ]
    mapping: Annotated[
        Dict[str, NetworkMappingConfig],
        Field(min_length=1),
    ]
    model: ModelConfig
    training: TrainingParametersConfig
    search: Optional[SearchConfig] = None
    validation: TrainingValidationConfig

    @model_validator(mode="after")
    def validate_torque_position_loss(self) -> TrainingConfig:
        loss = self.training.loss
        if loss.type != "torque_position":
            return self
        steps = loss.horizon_s / self.dataset.resampling.dt
        if not math.isclose(steps, round(steps)) or not (
            1 <= round(steps) < self.training.sequence.length
        ):
            raise ValueError(
                "horizon_s must span a whole number of steps from 1 to sequence.length - 1."
            )
        if len(self.output_features) != 1 or not set(self.output_features) <= {
            "actual_effort",
            "torque",
            "torque_residual",
        }:
            raise ValueError("torque_position requires one torque output feature.")
        required = {"actual_q", "actual_dq"}
        if "torque_residual" in self.output_features:
            required.add("position_error")
        if not required.issubset(self.input_features):
            raise ValueError(f"torque_position requires inputs {sorted(required)}.")
        for mapping in self.mapping.values():
            if not set(mapping.outputs).issubset(mapping.inputs):
                raise ValueError(
                    "torque_position requires the state of each output joint."
                )
        return self

    @model_validator(mode="after")
    def reject_explicit_null_optional_fields(self) -> TrainingConfig:
        for field_name in ("description", "tags", "search"):
            if (
                field_name in self.model_fields_set
                and getattr(self, field_name) is None
            ):
                raise ValueError(f"{field_name} cannot be null")
        checkpoint = self.training.checkpoint
        if checkpoint is not None and checkpoint.select_by is not None:
            if self.training.validation_ratio == 0:
                raise ValueError(
                    "Checkpoint selection requires validation experiments."
                )
            replay = [
                validator
                for validator in self.validation.validators
                if validator.entrypoint == "newton_replay"
            ]
            signals = replay[0].config.get("signals", ["position"]) if replay else []
            if (
                len(replay) != 1
                or replay[0].type != "simulation"
                or not isinstance(signals, list)
                or "position" not in signals
            ):
                raise ValueError(
                    "Checkpoint selection requires one newton_replay validator "
                    "with the position signal."
                )
        feedback = self.training.feedback
        if feedback is not None:
            if feedback.input not in self.input_features:
                raise ValueError(
                    f"feedback input {feedback.input!r} is not an input feature"
                )
            if feedback.output not in self.output_features:
                raise ValueError(
                    f"feedback output {feedback.output!r} is not an output feature"
                )
        return self
