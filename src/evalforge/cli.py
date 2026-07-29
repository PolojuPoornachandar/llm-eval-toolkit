"""Command-line entry point."""
from __future__ import annotations

from pathlib import Path

import click

from .config import EvalConfig
from .engine import EvalRunner
from .reporting.charts import generate_radar_chart, generate_score_histograms
from .reporting.markdown_report import generate_markdown_report


@click.command()
@click.option("--config", "config_path", required=True, type=click.Path(exists=True), help="Path to a YAML config file.")
@click.option("--benchmark", "benchmark_override", default=None, type=click.Path(exists=True), help="Override the dataset path from the config.")
@click.option("--output-dir", default="results", help="Directory to write results into.")
@click.option("--max-workers", default=None, type=int, help="Override the parallel worker count.")
def main(config_path: str, benchmark_override: str | None, output_dir: str, max_workers: int | None):
    """Run an LLM evaluation from a YAML config file."""
    config = EvalConfig.from_yaml(config_path)
    if max_workers:
        config.max_workers = max_workers

    dataset_path = benchmark_override or config.dataset_path
    runner = EvalRunner.from_config(config)

    click.echo(f"Running '{config.eval_name}' on {dataset_path} with metrics: {config.metrics}")
    results_df = runner.run(dataset_path)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results_df.to_json(out_dir / "results.json", orient="records", indent=2)

    report = generate_markdown_report(results_df, config.eval_name)
    (out_dir / "report.md").write_text(report)

    try:
        generate_radar_chart(results_df, str(out_dir / "radar_chart.png"))
        generate_score_histograms(results_df, str(out_dir))
    except ValueError as exc:
        click.echo(f"Skipping charts: {exc}")

    click.echo(f"Done. Results written to {out_dir}/")


if __name__ == "__main__":
    main()
