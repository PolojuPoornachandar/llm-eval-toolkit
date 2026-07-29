"""Human-readable markdown evaluation report."""
from __future__ import annotations

import pandas as pd


def _numeric_metric_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if df[c].dtype.kind in "fi" and not c.endswith("_details")]


def generate_markdown_report(df: pd.DataFrame, eval_name: str) -> str:
    numeric_cols = _numeric_metric_columns(df)

    lines = [f"# {eval_name}", "", "## Summary", "", f"- Total Examples: {len(df)}"]
    for col in numeric_cols:
        lines.append(f"- Average {col}: {df[col].mean():.4f}")

    lines += ["", "## Detailed Results", ""]
    header_cols = ["query"] + numeric_cols
    lines.append("| " + " | ".join(header_cols) + " |")
    lines.append("|" + "---|" * len(header_cols))
    for _, row in df.iterrows():
        query_preview = str(row.get("query", ""))[:60]
        values = [query_preview] + [f"{row[c]:.4f}" for c in numeric_cols]
        lines.append("| " + " | ".join(values) + " |")

    return "\n".join(lines)
