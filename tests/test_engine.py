import json

from evalforge.engine import EvalRunner, build_metrics
from evalforge.metrics.lexical import BleuMetric, RougeLMetric


def test_engine_runs_on_sample_dataset(tmp_path):
    data = [
        {
            "query": "What is Python?",
            "response": "Python is a programming language.",
            "expected_answer": "Python is a high-level programming language.",
        },
        {
            "query": "Capital of France?",
            "response": "Paris",
            "expected_answer": "Paris is the capital of France.",
        },
    ]
    dataset_path = tmp_path / "data.jsonl"
    dataset_path.write_text("\n".join(json.dumps(d) for d in data))

    runner = EvalRunner(metrics=[BleuMetric(), RougeLMetric()], max_workers=2)
    df = runner.run(str(dataset_path))

    assert len(df) == 2
    assert "BLEU" in df.columns
    assert "ROUGE-L" in df.columns


def test_engine_requires_at_least_one_metric():
    try:
        EvalRunner(metrics=[])
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_build_metrics_excludes_judge_by_default_config():
    metrics = build_metrics(["bleu", "rouge", "semantic"])
    assert len(metrics) == 3
