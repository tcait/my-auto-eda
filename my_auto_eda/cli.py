"""Command line interface for the auto EDA tool."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from .eda import analyse_csv
from .reporting import generate_markdown_report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate a quick exploratory data analysis report for a CSV file.",
    )
    parser.add_argument("csv_path", help="Path to the CSV file to be analysed.")
    parser.add_argument(
        "-o",
        "--output",
        default="auto_eda_report.md",
        help="Report output path (Markdown). Ignored when --stdout is passed.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=5,
        help="Number of sample rows and column samples to include in the report.",
    )
    parser.add_argument(
        "--top-categories",
        type=int,
        default=5,
        help="Number of top categorical values per column.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for sampling sample values.",
    )
    parser.add_argument(
        "--delimiter",
        "--sep",
        dest="delimiter",
        default=None,
        help="CSV delimiter. Defaults to comma when omitted.",
    )
    parser.add_argument(
        "--encoding",
        default=None,
        help="Input encoding passed to pandas.read_csv.",
    )
    parser.add_argument(
        "--limit-rows",
        type=int,
        default=None,
        help="Read only the first N rows from the CSV file.",
    )
    parser.add_argument(
        "--stdout",
        action="store_true",
        help="Do not write a file; print the full report to stdout instead.",
    )
    parser.add_argument(
        "--preview-lines",
        type=int,
        default=0,
        help="After writing the report, also print the first N lines to stdout.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    read_csv_kwargs = {}
    if args.delimiter:
        read_csv_kwargs["sep"] = args.delimiter
    if args.encoding:
        read_csv_kwargs["encoding"] = args.encoding
    if args.limit_rows:
        read_csv_kwargs["nrows"] = args.limit_rows

    analysis = analyse_csv(
        args.csv_path,
        sample_size=args.sample_size,
        top_categories=args.top_categories,
        random_state=args.random_state,
        read_csv_kwargs=read_csv_kwargs,
    )

    output_path = None if args.stdout else args.output
    report = generate_markdown_report(analysis, output_path=output_path)

    if args.stdout:
        print(report)
    else:
        resolved = Path(args.output).resolve()
        print(f"EDA report written to {resolved}")
        if args.preview_lines:
            lines = report.splitlines()
            preview = "\n".join(lines[: args.preview_lines])
            print("\nReport preview:\n")
            print(preview)
            if len(lines) > args.preview_lines:
                print("... (truncated)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
