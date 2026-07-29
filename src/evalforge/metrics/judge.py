"""LLM-as-a-judge: multi-dimensional scoring of a response via an LLM call."""
from __future__ import annotations

import json

from ..providers.llm_client import LLMClient
from .base import Metric, MetricOutcome

DEFAULT_DIMENSIONS = ["accuracy", "clarity", "completeness"]

JUDGE_PROMPT_TEMPLATE = """You are an impartial evaluator. Rate the RESPONSE to the QUERY on each \
dimension below, using a 0.0-1.0 scale (1.0 = excellent). Consider the REFERENCE answer and \
CONTEXT if provided.

QUERY: {query}
RESPONSE: {response}
REFERENCE: {reference}
CONTEXT: {context}

Dimensions to score: {dimensions}

Respond ONLY with valid JSON in this exact shape:
{{"scores": {{"<dimension>": <float 0-1>, ...}}, "reasoning": "<one sentence>"}}
"""


class LLMJudgeMetric(Metric):
    key = "judge"
    display_name = "LLM Judge"

    def __init__(self, client: LLMClient | None = None, dimensions: list[str] | None = None):
        self.client = client or LLMClient()
        self.dimensions = dimensions or DEFAULT_DIMENSIONS

    def score(
        self,
        query: str,
        response: str,
        reference: str | None = None,
        contexts: list[str] | None = None,
    ) -> MetricOutcome:
        prompt = JUDGE_PROMPT_TEMPLATE.format(
            query=query,
            response=response,
            reference=reference or "N/A",
            context=" ".join(contexts) if contexts else "N/A",
            dimensions=", ".join(self.dimensions),
        )
        raw = self.client.complete(prompt, temperature=0)
        try:
            parsed = json.loads(raw)
            dim_scores = parsed.get("scores", {})
            values = [float(v) for v in dim_scores.values()] or [0.0]
            overall = sum(values) / len(values)
            return MetricOutcome(
                self.display_name,
                round(overall, 4),
                {"dimension_scores": dim_scores, "reasoning": parsed.get("reasoning", "")},
            )
        except (json.JSONDecodeError, TypeError, ValueError):
            return MetricOutcome(self.display_name, 0.0, {"reason": "could not parse judge output", "raw": raw})
