"""Base contract every evaluation metric must implement."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class MetricOutcome:
    """Structured result returned by every metric for a single example."""

    metric_name: str
    score: float
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.metric_name, "score": self.score, "details": self.details}


class Metric(ABC):
    """Base class every evaluation metric must extend.

    Subclasses implement `score()` and set a unique `key` (used in config files
    and the metric registry) plus a human-readable `display_name`.
    """

    key: str = "base"
    display_name: str = "Base Metric"

    @abstractmethod
    def score(
        self,
        query: str,
        response: str,
        reference: str | None = None,
        contexts: list[str] | None = None,
    ) -> MetricOutcome:
        """Compute this metric for a single (query, response) example."""
        raise NotImplementedError
