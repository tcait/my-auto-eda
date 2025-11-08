"""Top-level package for the automatic EDA tool."""

from .eda import analyse_csv, analyse_dataframe
from .reporting import generate_markdown_report

__all__ = ["analyse_csv", "analyse_dataframe", "generate_markdown_report"]
