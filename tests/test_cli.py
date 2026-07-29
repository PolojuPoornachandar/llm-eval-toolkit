import json

from click.testing import CliRunner

from evalforge.cli import main


def test_cli_end_to_end(tmp_path):
    dataset = tmp_path / "data.jsonl"
    dataset.write_text(
        json.dumps(
            {
                "query": "What is Python?",
                "response": "Python is a programming language.",
                "expected_answer": "Python is a high-level programming language.",
            }
        )
    )

    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        f"""
eval_name: "CLI Test"
dataset_path: "{dataset}"
metrics:
  - bleu
  - rouge
  - semantic
"""
    )

    output_dir = tmp_path / "out"
    runner = CliRunner()
    result = runner.invoke(main, ["--config", str(config_path), "--output-dir", str(output_dir)])

    assert result.exit_code == 0, result.output
    assert (output_dir / "results.json").exists()
    assert (output_dir / "report.md").exists()
