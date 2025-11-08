"""Helpers for turning analysis output into a Markdown report."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, List, Mapping, Optional

import pandas as pd

from .eda import ColumnSummary


def generate_markdown_report(
    analysis: Mapping[str, Any],
    output_path: Optional[str | Path] = None,
) -> str:
    """Render the provided analysis dictionary into Markdown."""

    lines: List[str] = []
    info = analysis["general_info"]

    lines.append(f"# Auto EDA Report — {info['dataset_name']}")
    lines.append(f"_Generated on {datetime.now().isoformat(timespec='seconds')}_")
    lines.append("")

    lines.append("## Dataset Overview")
    lines.append(_format_dataset_overview(info))
    lines.append("")

    lines.append("## Column Overview")
    lines.append(_format_column_overview(analysis["column_summaries"]))
    lines.append("")

    lines.append("## Numeric Summary")
    lines.append(_frame_to_block(analysis["numeric_summary"]))
    lines.append("")

    lines.append("## Missing Data")
    lines.append(_frame_to_block(analysis["missing_summary"]))
    lines.append("")

    lines.append("## Categorical Columns")
    lines.append(_format_categorical(analysis["categorical_summary"]))
    lines.append("")

    lines.append("## Correlations")
    lines.append(_frame_to_block(analysis["correlation_matrix"]))
    lines.append("")

    lines.append("## Sample Rows")
    lines.append(_frame_to_block(analysis["sample_rows"]))
    lines.append("")

    lines.append("## Automated Insights")
    insights = analysis.get("insights") or []
    if insights:
        for insight in insights:
            lines.append(f"- {insight}")
    else:
        lines.append("_No automated insights available._")

    lines.append("")
    lines.append("## Recommendations")
    lines.append(_format_recommendations(analysis.get("recommendations")))

    report = "\n".join(lines).strip() + "\n"
    if output_path:
        path = Path(output_path)
        path.write_text(report, encoding="utf-8")
    return report


def _format_dataset_overview(info: Mapping[str, Any]) -> str:
    bullets = [
        f"- Rows: {info['rows']}",
        f"- Columns: {info['columns']}",
        f"- Duplicate rows: {info['duplicated_rows']}",
        f"- Memory usage: {info['memory_mb']} MB",
    ]
    return "\n".join(bullets)


def _format_column_overview(columns: Iterable[ColumnSummary]) -> str:
    rows = []
    for summary in columns:
        rows.append(
            {
                "column": summary.name,
                "dtype": summary.dtype,
                "non_null": summary.non_null,
                "missing_pct": summary.missing_pct,
                "unique": summary.unique,
                "notes": "; ".join(summary.notes),
            }
        )
    if not rows:
        return "_No columns to summarize._"

    frame = pd.DataFrame(rows).set_index("column")
    return _frame_to_block(frame)


def _format_categorical(summary: Mapping[str, pd.Series]) -> str:
    if not summary:
        return "_No categorical columns detected._"
    parts: List[str] = []
    for column, counts in summary.items():
        parts.append(f"### {column}")
        parts.append(_series_to_block(counts))
        parts.append("")
    return "\n".join(parts).strip()


def _frame_to_block(frame: pd.DataFrame, max_rows: int = 20) -> str:
    if frame is None or frame.empty:
        return "_Not available._"
    display = frame.copy()
    if max_rows and len(display) > max_rows:
        display = display.head(max_rows)
    return "```\n" + display.to_string() + "\n```"


def _series_to_block(series: pd.Series, max_rows: int = 20) -> str:
    if series is None or series.empty:
        return "_Not available._"
    display = series.copy()
    if max_rows and len(display) > max_rows:
        display = display.head(max_rows)
    return "```\n" + display.to_string() + "\n```"


def _format_recommendations(recommendations: Optional[List[str]]) -> str:
    if not recommendations:
        return "_No recommendations available._"
    return "\n".join(f"- {item}" for item in recommendations)
