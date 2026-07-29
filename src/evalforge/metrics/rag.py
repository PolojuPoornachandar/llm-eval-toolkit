"""RAG-specific metrics: Faithfulness, Context Relevancy, Answer Relevancy.

Implemented as deterministic TF-IDF cosine-similarity overlap scores by default,
so they run fully offline with no API calls. This is an explicit design choice
(simpler and reproducible) rather than an NLI-decomposition or LLM-judged approach.
"""
from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .base import Metric, MetricOutcome


def _tfidf_similarity(a: str, b: str) -> float:
    if not a.strip() or not b.strip():
        return 0.0
    vectorizer = TfidfVectorizer().fit([a, b])
    vectors = vectorizer.transform([a, b])
    return float(cosine_similarity(vectors[0], vectors[1])[0][0])


class FaithfulnessMetric(Metric):
    """How well the response is grounded in the retrieved contexts."""

    key = "faithfulness"
    display_name = "Faithfulness"

    def score(
        self,
        query: str,
        response: str,
        reference: str | None = None,
        contexts: list[str] | None = None,
    ) -> MetricOutcome:
        if not contexts:
            return MetricOutcome(self.display_name, 0.0, {"reason": "no contexts provided"})
        joined = " ".join(contexts)
        sim = _tfidf_similarity(response, joined)
        return MetricOutcome(self.display_name, round(sim, 4), {"contexts_used": len(contexts)})


class ContextRelevancyMetric(Metric):
    """How relevant the retrieved contexts are to the original query."""

    key = "context_relevancy"
    display_name = "Context Relevancy"

    def score(
        self,
        query: str,
        response: str,
        reference: str | None = None,
        contexts: list[str] | None = None,
    ) -> MetricOutcome:
        if not contexts:
            return MetricOutcome(self.display_name, 0.0, {"reason": "no contexts provided"})
        per_context = [_tfidf_similarity(query, c) for c in contexts]
        avg = sum(per_context) / len(per_context)
        return MetricOutcome(
            self.display_name, round(avg, 4), {"per_context_scores": [round(s, 4) for s in per_context]}
        )


class AnswerRelevancyMetric(Metric):
    """How relevant the response is to the original query."""

    key = "answer_relevancy"
    display_name = "Answer Relevancy"

    def score(
        self,
        query: str,
        response: str,
        reference: str | None = None,
        contexts: list[str] | None = None,
    ) -> MetricOutcome:
        sim = _tfidf_similarity(query, response)
        return MetricOutcome(self.display_name, round(sim, 4), {})
