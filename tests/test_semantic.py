from evalforge.metrics.semantic import SemanticSimilarityMetric


def test_semantic_similarity_identical_text():
    m = SemanticSimilarityMetric()
    result = m.score(
        query="q",
        response="python is a programming language",
        reference="python is a programming language",
    )
    assert result.score > 0.9
    assert result.details["backend"] == "tfidf"


def test_semantic_similarity_missing_reference():
    m = SemanticSimilarityMetric()
    result = m.score(query="q", response="hello", reference=None)
    assert result.score == 0.0


def test_semantic_similarity_dissimilar_text():
    m = SemanticSimilarityMetric()
    result = m.score(query="q", response="cats sleep all day", reference="stock markets crashed today")
    assert result.score < 0.5
