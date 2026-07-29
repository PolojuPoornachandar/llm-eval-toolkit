from evalforge.metrics.lexical import BleuMetric, RougeLMetric


def test_bleu_perfect_match():
    m = BleuMetric()
    result = m.score(query="q", response="the cat sat on the mat", reference="the cat sat on the mat")
    assert result.score > 0.9


def test_bleu_no_reference():
    m = BleuMetric()
    result = m.score(query="q", response="hello", reference=None)
    assert result.score == 0.0


def test_bleu_empty_response():
    m = BleuMetric()
    result = m.score(query="q", response="", reference="something")
    assert result.score == 0.0


def test_rouge_l_partial_overlap():
    m = RougeLMetric()
    result = m.score(query="q", response="the cat sat", reference="the cat sat on the mat")
    assert 0 < result.score < 1


def test_rouge_l_no_reference():
    m = RougeLMetric()
    result = m.score(query="q", response="hello", reference=None)
    assert result.score == 0.0
