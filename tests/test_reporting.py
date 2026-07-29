from pathlib import Path

import pandas as pd

from evalforge.reporting.charts import generate_radar_chart, generate_score_histograms
from evalforge.reporting.markdown_report import generate_markdown_report


def _sample_df():
    return pd.DataFrame({"query": ["q1", "q2"], "BLEU": [0.5, 0.7], "ROUGE-L": [0.6, 0.8]})


def test_markdown_report_contains_summary():
    report = generate_markdown_report(_sample_df(), "My Eval")
    assert "My Eval" in report
    assert "Average BLEU" in report
    assert "Average ROUGE-L" in report


def test_radar_chart_written(tmp_path):
    path = tmp_path / "radar.png"
    generate_radar_chart(_sample_df(), str(path))
    assert path.exists()


def test_histograms_written(tmp_path):
    paths = generate_score_histograms(_sample_df(), str(tmp_path))
    assert len(paths) == 2
    for p in paths:
        assert Path(p).exists()
