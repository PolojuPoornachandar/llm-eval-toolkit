import pytest
from pydantic import ValidationError

from evalforge.config import EvalConfig


def test_valid_config_defaults():
    cfg = EvalConfig(eval_name="Test", dataset_path="data.jsonl")
    assert cfg.max_workers == 4
    assert cfg.metrics == ["bleu", "rouge"]


def test_invalid_metric_raises():
    with pytest.raises(ValidationError):
        EvalConfig(eval_name="Test", dataset_path="data.jsonl", metrics=["not_a_real_metric"])


def test_invalid_max_workers_raises():
    with pytest.raises(ValidationError):
        EvalConfig(eval_name="Test", dataset_path="data.jsonl", max_workers=0)


def test_from_yaml(tmp_path):
    yaml_content = """
eval_name: "My Eval"
dataset_path: "benchmarks/sample_benchmark.jsonl"
metrics:
  - bleu
  - rouge
  - semantic
judge:
  provider: "groq"
  model: "llama-3.3-70b-versatile"
"""
    p = tmp_path / "config.yaml"
    p.write_text(yaml_content)
    cfg = EvalConfig.from_yaml(str(p))
    assert cfg.eval_name == "My Eval"
    assert cfg.judge.provider == "groq"
