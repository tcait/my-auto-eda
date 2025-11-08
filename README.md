My Auto EDA Tool
================

This project provides a lightweight command line utility that ingests any CSV file
and generates a Markdown exploratory data analysis (EDA) report. The output includes:

- dataset-level metadata (shape, memory usage, duplicate counts)
- column overview with missingness, sample values, and quick notes
- numeric statistics (percentiles, skew, kurtosis, and missing percentages)
- categorical value counts limited to the most frequent categories
- correlation matrix for numeric columns
- automated insights and recommendations that highlight potential data issues

## Installation

The project uses [Poetry](https://python-poetry.org/). To install dependencies:

```bash
poetry install
```

## Usage

Run the CLI by pointing it at any CSV file:

```bash
poetry run auto-eda path/to/data.csv -o eda_report.md --preview-lines 20
```

Common options:

- `--sample-size`: number of dataset rows to display and sample values per column (default: 5)
- `--top-categories`: number of top categorical values to report (default: 5)
- `--delimiter`: specify a custom delimiter (default: comma)
- `--limit-rows`: only read the first N rows, useful for very large files
- `--stdout`: print the full report to the console instead of writing a file

The generated Markdown report can be opened in any text editor or rendered on platforms
like GitHub for quick sharing.

## Interactive dashboard

Spin up the local dashboard (served over a simple built-in HTTP server) to explore charts
and recommendations interactively:

```bash
poetry run auto-eda-serve data/bmw-data.csv --port 8500
```

Open the printed URL (for example `http://127.0.0.1:8500`) to:

- switch between histograms for each numeric feature
- compare any pair of numeric columns via an interactive scatter plot
- review categorical breakdowns via bar charts
- scan data quality tables, sample rows, and auto-generated recommendations

Stop the dashboard with `Ctrl+C` in the terminal once finished.
