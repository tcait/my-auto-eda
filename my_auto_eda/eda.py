"""Core logic for loading datasets and computing exploratory summaries."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import pandas as pd
from pandas.api import types as ptypes


@dataclass
class ColumnSummary:
    """Structured representation of a single column overview."""

    name: str
    dtype: str
    non_null: int
    missing: int
    missing_pct: float
    unique: int
    sample_values: List[str]
    notes: List[str]
    numeric_stats: Optional[Dict[str, float]] = None
    top_categories: Optional[List[Dict[str, Any]]] = None


def analyse_csv(
    csv_path: str | Path,
    *,
    sample_size: int = 5,
    top_categories: int = 5,
    random_state: int = 42,
    read_csv_kwargs: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Load a CSV file and produce an analysis dictionary."""

    if read_csv_kwargs is None:
        read_csv_kwargs = {}

    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    dataframe = pd.read_csv(path, **read_csv_kwargs)
    return analyse_dataframe(
        dataframe,
        dataset_name=path.name,
        sample_size=sample_size,
        top_categories=top_categories,
        random_state=random_state,
    )


def analyse_dataframe(
    dataframe: pd.DataFrame,
    *,
    dataset_name: str | None = None,
    sample_size: int = 5,
    top_categories: int = 5,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Compute descriptive statistics and metadata for the dataframe."""

    df = dataframe.copy()
    general_info = _dataset_overview(df, dataset_name)
    column_summaries = _column_overview(
        df,
        sample_size=sample_size,
        top_categories=top_categories,
        random_state=random_state,
    )
    numeric_summary = _numeric_summary(df)
    categorical_summary = _categorical_summary(df, top_categories)
    missing_summary = _missing_summary(df)
    correlation_matrix = _correlation_matrix(df)
    sample_rows = df.head(sample_size)
    insights = _generate_insights(df, column_summaries, correlation_matrix)
    recommendations = _generate_recommendations(
        df, column_summaries, correlation_matrix, insights
    )

    return {
        "general_info": general_info,
        "column_summaries": column_summaries,
        "numeric_summary": numeric_summary,
        "categorical_summary": categorical_summary,
        "missing_summary": missing_summary,
        "correlation_matrix": correlation_matrix,
        "sample_rows": sample_rows,
        "insights": insights,
        "recommendations": recommendations,
    }


def _dataset_overview(df: pd.DataFrame, dataset_name: Optional[str]) -> Dict[str, Any]:
    memory_mb = df.memory_usage(deep=True).sum() / (1024**2)
    duplicated_rows = int(df.duplicated().sum())
    return {
        "dataset_name": dataset_name or "in-memory dataframe",
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": list(df.columns),
        "memory_mb": round(memory_mb, 3),
        "duplicated_rows": duplicated_rows,
    }


def _column_overview(
    df: pd.DataFrame,
    *,
    sample_size: int,
    top_categories: int,
    random_state: int,
) -> List[ColumnSummary]:
    summaries: List[ColumnSummary] = []
    for column in df.columns:
        series = df[column]
        non_null = series.notna().sum()
        missing = series.isna().sum()
        missing_pct = (missing / len(df)) * 100 if len(df) else 0.0
        unique = series.nunique(dropna=True)
        dtype = str(series.dtype)
        sample_count = min(sample_size, int(non_null))
        sample_values: List[str] = []
        if sample_count:
            sample_values = (
                series.dropna()
                .astype(str)
                .sample(sample_count, random_state=random_state, replace=False)
                .tolist()
            )
        notes: List[str] = []

        numeric_stats = None
        top_cats = None

        if ptypes.is_numeric_dtype(series):
            desc = series.describe(percentiles=[0.05, 0.5, 0.95])
            numeric_stats = {
                "mean": float(desc.get("mean", float("nan"))),
                "std": float(desc.get("std", float("nan"))),
                "min": float(desc.get("min", float("nan"))),
                "5%": float(desc.get("5%", float("nan"))),
                "50%": float(desc.get("50%", float("nan"))),
                "95%": float(desc.get("95%", float("nan"))),
                "max": float(desc.get("max", float("nan"))),
            }
            if numeric_stats["std"] == 0:
                notes.append("constant numeric column")
        else:
            top_values = (
                series.value_counts(dropna=True)
                .head(top_categories)
                .rename_axis("value")
                .reset_index(name="count")
            )
            if not top_values.empty:
                top_values["count"] = pd.to_numeric(top_values["count"], errors="coerce")
                top_values["percentage"] = (
                    top_values["count"] / non_null * 100 if non_null else 0
                )
                top_cats = top_values.to_dict(orient="records")
            if unique == 1 and non_null:
                notes.append("constant value")

        if missing_pct > 50:
            notes.append("more than 50% missing")

        summaries.append(
            ColumnSummary(
                name=column,
                dtype=dtype,
                non_null=int(non_null),
                missing=int(missing),
                missing_pct=round(missing_pct, 2),
                unique=int(unique),
                sample_values=sample_values,
                notes=notes,
                numeric_stats=numeric_stats,
                top_categories=top_cats,
            )
        )

    return summaries


def _numeric_summary(df: pd.DataFrame) -> pd.DataFrame:
    numeric_df = df.select_dtypes(include="number")
    if numeric_df.empty:
        return pd.DataFrame()
    summary = numeric_df.describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]).T
    summary["missing_pct"] = (
        (numeric_df.isna().sum() / len(df)).round(4) * 100 if len(df) else 0
    )
    summary["skew"] = numeric_df.skew(numeric_only=True)
    summary["kurtosis"] = numeric_df.kurtosis(numeric_only=True)
    return summary


def _categorical_summary(df: pd.DataFrame, top_categories: int) -> Dict[str, pd.Series]:
    categorical_df = df.select_dtypes(include=["object", "category", "bool"])
    summary: Dict[str, pd.Series] = {}
    for column in categorical_df:
        counts = categorical_df[column].value_counts(dropna=True).head(top_categories)
        summary[column] = counts
    return summary


def _missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    missing_counts = df.isna().sum()
    missing_pct = (missing_counts / len(df)) * 100 if len(df) else 0
    return pd.DataFrame({"missing_count": missing_counts, "missing_pct": missing_pct})


def _correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    numeric_df = df.select_dtypes(include="number")
    if numeric_df.shape[1] < 2:
        return pd.DataFrame()
    return numeric_df.corr(numeric_only=True)


def _generate_insights(
    df: pd.DataFrame,
    column_summaries: Iterable[ColumnSummary],
    correlation_matrix: pd.DataFrame,
) -> List[str]:
    insights: List[str] = []
    high_missing = [
        summary
        for summary in column_summaries
        if summary.missing_pct > 30 and summary.missing_pct < 100
    ]
    if high_missing:
        cols = ", ".join(f"{c.name} ({c.missing_pct:.1f}%)" for c in high_missing)
        insights.append(f"Columns with notable missingness: {cols}.")

    zero_variance = [
        summary.name
        for summary in column_summaries
        if summary.numeric_stats and summary.numeric_stats.get("std") == 0
    ]
    if zero_variance:
        insights.append(
            "Zero variance numeric columns detected: " + ", ".join(zero_variance) + "."
        )

    duplicates = int(df.duplicated().sum())
    if duplicates:
        insights.append(f"Detected {duplicates} duplicated rows.")

    if not correlation_matrix.empty:
        corr = correlation_matrix.abs()
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        high_pairs = upper.stack().sort_values(ascending=False)
        high_pairs = high_pairs[high_pairs >= 0.7].head(5)
        if not high_pairs.empty:
            formatted = ", ".join(
                f"{a} & {b} ({value:.2f})" for (a, b), value in high_pairs.items()
            )
            insights.append(
                "Highly correlated numeric column pairs detected: " + formatted + "."
            )

    return insights


def _generate_recommendations(
    df: pd.DataFrame,
    column_summaries: Iterable[ColumnSummary],
    correlation_matrix: pd.DataFrame,
    base_insights: Iterable[str],
) -> List[str]:
    """Derive additional recommendations building on the baseline insights."""

    recommendations: List[str] = list(base_insights)

    for summary in column_summaries:
        if summary.non_null:
            unique_ratio = summary.unique / summary.non_null
            if unique_ratio > 0.9 and summary.unique > 50:
                recommendations.append(
                    f"{summary.name} looks identifier-like (unique_ratio ≈ {unique_ratio:.2f}); "
                    "consider excluding it from modelling."
                )
        if summary.top_categories:
            top_entry = summary.top_categories[0]
            percentage = float(top_entry.get("percentage") or 0)
            if percentage >= 60:
                recommendations.append(
                    f"{summary.name} is dominated by {top_entry['value']} "
                    f"({percentage:.1f}%); segmenting remaining categories may surface signal."
                )
        if summary.missing_pct >= 20:
            recommendations.append(
                f"{summary.name} has {summary.missing_pct:.1f}% missing values; "
                "plan an imputation strategy or consider dropping."
            )

    numeric_df = df.select_dtypes(include="number")
    if not numeric_df.empty:
        skew = numeric_df.skew(numeric_only=True).abs()
        skewed = skew[skew > 1]
        if not skewed.empty:
            cols = ", ".join(f"{col} (skew {value:.2f})" for col, value in skewed.items())
            recommendations.append(
                f"Highly skewed numeric columns detected: {cols}. Consider "
                "transformations (log/Box-Cox) before modelling."
            )

    if not correlation_matrix.empty:
        corr = correlation_matrix.abs()
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        moderate_pairs = upper.stack().sort_values(ascending=False)
        moderate_pairs = moderate_pairs[(moderate_pairs >= 0.4) & (moderate_pairs < 0.7)]
        if not moderate_pairs.empty:
            pair = moderate_pairs.index[0]
            value = moderate_pairs.iloc[0]
            recommendations.append(
                f"{pair[0]} and {pair[1]} show moderate correlation ({value:.2f}); "
                "combining or orthogonalising features could help."
            )

    if recommendations:
        unique_recs: List[str] = []
        seen: set[str] = set()
        for rec in recommendations:
            if rec not in seen:
                unique_recs.append(rec)
                seen.add(rec)
        return unique_recs

    return ["No automated recommendations available yet."]
