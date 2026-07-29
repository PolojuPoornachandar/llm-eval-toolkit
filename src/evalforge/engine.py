"""Core evaluation engine: metric registry + parallel runner."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

from .config import EvalConfig, JudgeConfig
from .metrics.base import Metric
from .metrics.judge import LLMJudgeMetric
from .metrics.lexical import BleuMetric, RougeLMetric
from .metrics.rag import (
    AnswerRelevancyMetric,
    ContextRelevancyMetric,
    FaithfulnessMetric,
)
from .metrics.semantic import SemanticSimilarityMetric
from .providers.llm_client import LLMClient
from .utils.dataset import load_jsonl

METRIC_REGISTRY: dict[str, type[Metric]] = {
    "bleu": BleuMetric,
    "rouge": RougeLMetric,
    "semantic": SemanticSimilarityMetric,
    "faithfulness": FaithfulnessMetric,
    "context_relevancy": ContextRelevancyMetric,
    "answer_relevancy": AnswerRelevancyMetric,
    "judge": LLMJudgeMetric,
}


def build_metrics(names: list[str], judge_config: JudgeConfig | None = None) -> list[Metric]:
    """Instantiate metric objects from their registry keys."""
    metrics: list[Metric] = []
    for name in names:
        cls = METRIC_REGISTRY[name]
        if name == "judge":
            jc = judge_config or JudgeConfig()
            client = LLMClient(provider=jc.provider, model=jc.model)
            metrics.append(cls(client=client, dimensions=jc.dimensions))
        else:
            metrics.append(cls())
    return metrics


class EvalRunner:
    """Runs a list of metrics over a JSONL dataset, in parallel, and returns a DataFrame."""

    def __init__(self, metrics: list[Metric], max_workers: int = 4):
        if not metrics:
            raise ValueError("EvalRunner requires at least one metric.")
        self.metrics = metrics
        self.max_workers = max_workers

    def _evaluate_example(self, example: dict) -> dict:
        row: dict = {
            "query": example.get("query", ""),
            "response": example.get("response", ""),
            "expected_answer": example.get("expected_answer"),
        }
        for metric in self.metrics:
            outcome = metric.score(
                query=example.get("query", ""),
                response=example.get("response", ""),
                reference=example.get("expected_answer"),
                contexts=example.get("retrieved_contexts"),
            )
            row[outcome.metric_name] = outcome.score
            row[f"{outcome.metric_name}_details"] = outcome.details
        return row

    def run(self, dataset_path: str) -> pd.DataFrame:
        examples = load_jsonl(dataset_path)
        if not examples:
            raise ValueError(f"Dataset at {dataset_path} contains no examples.")

        results: list[dict | None] = [None] * len(examples)
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            futures = {pool.submit(self._evaluate_example, ex): i for i, ex in enumerate(examples)}
            for future in as_completed(futures):
                results[futures[future]] = future.result()

        return pd.DataFrame(results)

    @classmethod
    def from_config(cls, config: EvalConfig) -> EvalRunner:
        metrics = build_metrics(config.metrics, config.judge)
        return cls(metrics=metrics, max_workers=config.max_workers)
