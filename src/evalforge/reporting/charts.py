"""Radar chart + per-metric score histograms."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _numeric_metric_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if df[c].dtype.kind in "fi" and not c.endswith("_details")]


def generate_radar_chart(df: pd.DataFrame, output_path: str) -> str:
    cols = _numeric_metric_columns(df)
    if not cols:
        raise ValueError("No numeric metric columns found to chart.")

    averages = [df[c].mean() for c in cols]
    angles = np.linspace(0, 2 * np.pi, len(cols), endpoint=False).tolist()
    averages_closed = averages + averages[:1]
    angles_closed = angles + angles[:1]

    fig, ax = plt.subplots(subplot_kw={"projection": "polar"}, figsize=(6, 6))
    ax.plot(angles_closed, averages_closed, linewidth=2)
    ax.fill(angles_closed, averages_closed, alpha=0.25)
    ax.set_xticks(angles)
    ax.set_xticklabels(cols)
    ax.set_ylim(0, 1)
    ax.set_title("Average Metric Scores")

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def generate_score_histograms(df: pd.DataFrame, output_dir: str) -> list[str]:
    cols = _numeric_metric_columns(df)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    written = []
    for col in cols:
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.hist(df[col].dropna(), bins=10, range=(0, 1))
        ax.set_title(f"{col} distribution")
        ax.set_xlabel("score")
        ax.set_ylabel("count")
        path = out_dir / f"{col.lower().replace(' ', '_')}_histogram.png"
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        written.append(str(path))
    return written
