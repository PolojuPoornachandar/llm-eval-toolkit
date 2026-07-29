import json

from evalforge.metrics.judge import LLMJudgeMetric


class FakeGoodClient:
    def complete(self, prompt, temperature=0.0):
        return json.dumps({"scores": {"accuracy": 0.9, "clarity": 0.8}, "reasoning": "Looks good."})


class FakeBadClient:
    def complete(self, prompt, temperature=0.0):
        return "not valid json"


def test_judge_parses_scores():
    m = LLMJudgeMetric(client=FakeGoodClient())
    result = m.score(query="q", response="r", reference="ref")
    assert 0.8 <= result.score <= 0.9
    assert "dimension_scores" in result.details


def test_judge_handles_bad_json():
    m = LLMJudgeMetric(client=FakeBadClient())
    result = m.score(query="q", response="r")
    assert result.score == 0.0
    assert "reason" in result.details
