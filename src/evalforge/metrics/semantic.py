"""Semantic similarity metric.

Default backend is TF-IDF + cosine similarity: fast, deterministic, fully offline,
and dependency-light. If `use_sentence_transformers=True` and the optional
`sentence-transformers` package + model are available, a neural embedding backend
is used instead (falls back silently to TF-IDF if unavailable).
"""
from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .base import Metric, MetricOutcome


class SemanticSimilarityMetric(Metric):
    key = "semantic"
    display_name = "Semantic Similarity"

    def __init__(self, use_sentence_transformers: bool = False, model_name: str = "all-MiniLM-L6-v2"):
        self._st_model = None
        if use_sentence_transformers:
            try:
                from sentence_transformers import SentenceTransformer

                self._st_model = SentenceTransformer(model_name)
            except Exception:  # noqa: BLE001 - optional dep can fail in many ways; fall back to TF-IDF
                self._st_model = None

    def score(
        self,
        query: str,
        response: str,
        reference: str | None = None,
        contexts: list[str] | None = None,
    ) -> MetricOutcome:
        if not reference:
            return MetricOutcome(self.display_name, 0.0, {"reason": "no reference provided"})
        if not response.strip() or not reference.strip():
            return MetricOutcome(self.display_name, 0.0, {"reason": "empty text"})

        if self._st_model is not None:
            embeddings = self._st_model.encode([response, reference])
            sim = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]
            backend = "sentence-transformers"
        else:
            vectorizer = TfidfVectorizer().fit([response, reference])
            vectors = vectorizer.transform([response, reference])
            sim = cosine_similarity(vectors[0], vectors[1])[0][0]
            backend = "tfidf"

        return MetricOutcome(self.display_name, round(float(sim), 4), {"backend": backend})
