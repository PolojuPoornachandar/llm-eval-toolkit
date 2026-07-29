from evalforge.metrics.rag import AnswerRelevancyMetric, ContextRelevancyMetric, FaithfulnessMetric


def test_faithfulness_grounded_response():
    m = FaithfulnessMetric()
    result = m.score(
        query="What is Python?",
        response="Python is a popular programming language.",
        contexts=["Python is a popular high-level programming language."],
    )
    assert result.score > 0.3


def test_faithfulness_no_contexts():
    m = FaithfulnessMetric()
    result = m.score(query="q", response="r", contexts=None)
    assert result.score == 0.0


def test_context_relevancy():
    m = ContextRelevancyMetric()
    result = m.score(
        query="capital of France",
        response="Paris",
        contexts=["Paris is the capital of France."],
    )
    assert result.score > 0


def test_answer_relevancy():
    m = AnswerRelevancyMetric()
    result = m.score(query="capital of France", response="Paris is the capital of France")
    assert result.score > 0
