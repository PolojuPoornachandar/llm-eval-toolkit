"""Schema-validated configuration for an evaluation run."""
from __future__ import annotations

import yaml
from pydantic import BaseModel, Field, field_validator

SUPPORTED_METRICS = {
    "bleu",
    "rouge",
    "semantic",
    "faithfulness",
    "context_relevancy",
    "answer_relevancy",
    "judge",
}


class JudgeConfig(BaseModel):
    """Settings for the LLM-as-a-judge metric."""

    provider: str = "groq"
    model: str | None = None
    dimensions: list[str] = Field(
        default_factory=lambda: ["accuracy", "clarity", "completeness"]
    )


class EvalConfig(BaseModel):
    """Top-level configuration for a single evaluation run."""

    eval_name: str
    dataset_path: str
    metrics: list[str] = Field(default_factory=lambda: ["bleu", "rouge"])
    judge: JudgeConfig = Field(default_factory=JudgeConfig)
    max_workers: int = 4

    @field_validator("metrics")
    @classmethod
    def _validate_metrics(cls, value: list[str]) -> list[str]:
        unknown = set(value) - SUPPORTED_METRICS
        if unknown:
            raise ValueError(
                f"Unknown metric(s): {sorted(unknown)}. "
                f"Supported metrics: {sorted(SUPPORTED_METRICS)}"
            )
        return value

    @field_validator("max_workers")
    @classmethod
    def _validate_workers(cls, value: int) -> int:
        if value < 1:
            raise ValueError("max_workers must be at least 1")
        return value

    @classmethod
    def from_yaml(cls, path: str) -> EvalConfig:
        with open(path) as f:
            data = yaml.safe_load(f) or {}
        return cls(**data)
