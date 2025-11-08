"""Minimal local dashboard server that renders Auto EDA output with charts."""

from __future__ import annotations

import argparse
import http.server
import json
import socketserver
from html import escape
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from .eda import ColumnSummary, analyse_dataframe


def parse_args(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Serve a local dashboard with interactive Auto EDA visuals.",
    )
    parser.add_argument("csv_path", help="Path to the CSV file to be analysed.")
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Interface to bind the dashboard to (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port used for the local dashboard (default: 8000).",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=5,
        help="Number of dataset rows to display within the dashboard tables.",
    )
    parser.add_argument(
        "--top-categories",
        type=int,
        default=5,
        help="Number of top categorical values per column.",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def build_chart_payload(df: pd.DataFrame, *, max_sample: int = 1000) -> Dict[str, Any]:
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    categorical_cols = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

    histograms: Dict[str, Dict[str, List[float]]] = {}
    for column in numeric_cols:
        values = df[column].dropna()
        if values.empty:
            continue
        bins = min(30, max(10, int(len(values) ** 0.5)))
        counts, edges = np.histogram(values, bins=bins)
        centres = ((edges[:-1] + edges[1:]) / 2).tolist()
        histograms[column] = {
            "bin_centres": [float(value) for value in centres],
            "counts": [int(value) for value in counts.tolist()],
        }

    numeric_sample_rows: List[List[float]] = []
    numeric_sample_columns: List[str] = []
    if numeric_cols:
        sample_df = df[numeric_cols].dropna()
        if len(sample_df) > max_sample:
            sample_df = sample_df.sample(max_sample, random_state=42)
        numeric_sample_columns = list(sample_df.columns)
        numeric_sample_rows = sample_df.astype(float).values.tolist()

    categorical_breakdown: Dict[str, List[Dict[str, Any]]] = {}
    for column in categorical_cols:
        counts = (
            df[column]
            .dropna()
            .astype(str)
            .value_counts()
            .head(10)
            .reset_index(name="count")
        )
        counts.columns = ["category", "count"]
        if counts.empty:
            continue
        categorical_breakdown[column] = [
            {"category": row["category"], "count": int(row["count"])} for _, row in counts.iterrows()
        ]

    return {
        "histograms": histograms,
        "numericSample": {
            "columns": numeric_sample_columns,
            "rows": numeric_sample_rows,
        },
        "categorical": categorical_breakdown,
    }


def _frame_to_html(frame: pd.DataFrame, *, max_rows: int = 20) -> str:
    if frame is None or frame.empty:
        return "<p class='muted'>Not available.</p>"
    display = frame.copy()
    if max_rows and len(display) > max_rows:
        display = display.head(max_rows)
    table_html = (
        display.to_html(index=False, classes="data-table", escape=False, border=0)
        .replace('class="dataframe data-table"', 'class="data-table"')
    )
    return f"<div class='table-scroll'>{table_html}</div>"


def _column_overview_table(column_summaries: Iterable[ColumnSummary]) -> str:
    rows = []
    for summary in column_summaries:
        rows.append(
            {
                "Column": summary.name,
                "Type": summary.dtype,
                "Non-null": summary.non_null,
                "Missing %": f"{summary.missing_pct:.1f}",
                "Unique": summary.unique,
                "Notes": ", ".join(summary.notes) or "—",
            }
        )
    if not rows:
        return "<p class='muted'>No columns available.</p>"
    frame = pd.DataFrame(rows)
    return _frame_to_html(frame, max_rows=50)


def render_dashboard_html(
    general_info: Dict[str, Any],
    column_table_html: str,
    numeric_summary_html: str,
    missing_html: str,
    sample_html: str,
    recommendations: List[str],
    chart_payload: Dict[str, Any],
) -> str:
    dataset_name = general_info.get("dataset_name", "Dataset")
    recommendations_html = (
        "<ul class='recommendations'>"
        + "".join(f"<li>{escape(item)}</li>" for item in recommendations)
        + "</ul>"
        if recommendations
        else "<p class='muted'>No recommendations to display.</p>"
    )
    chart_json = json.dumps(chart_payload)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="utf-8" />
    <title>Caitlin's Auto EDA Tool-ey — {escape(dataset_name)}</title>
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <script src="https://cdn.plot.ly/plotly-2.32.0.min.js"></script>
    <style>
        :root {{
            --bg: #12031b;
            --bg-glow: radial-gradient(circle at top right, rgba(255, 153, 255, 0.25), transparent 45%),
                        radial-gradient(circle at bottom left, rgba(236, 72, 153, 0.2), transparent 40%);
            --card: rgba(255, 255, 255, 0.06);
            --card-strong: rgba(255, 255, 255, 0.1);
            --accent: #ec4899;
            --accent-strong: #f472b6;
            --muted: #f9a8d4;
            --text: #fdf2f8;
        }}
        body {{
            margin: 0;
            padding: 2rem;
            font-family: "Space Grotesk", "Segoe UI", system-ui, -apple-system, sans-serif;
            background: var(--bg);
            background-image: var(--bg-glow);
            color: var(--text);
            min-height: 100vh;
            display: flex;
            justify-content: center;
        }}
        .page {{
            width: min(1100px, 100%);
        }}
        .hero {{
            background: linear-gradient(135deg, rgba(236, 72, 153, 0.35), rgba(88, 28, 135, 0.25));
            border: 1px solid rgba(249, 168, 212, 0.35);
            border-radius: 1.25rem;
            padding: 1.5rem;
            box-shadow: 0 20px 60px rgba(236, 72, 153, 0.25);
            margin-bottom: 2rem;
            position: relative;
            overflow: hidden;
        }}
        .hero::after {{
            content: "✿";
            font-size: 6rem;
            color: rgba(255, 255, 255, 0.08);
            position: absolute;
            top: -10px;
            right: 30px;
        }}
        header {{
            display: flex;
            flex-direction: column;
            gap: 0.4rem;
        }}
        h1 {{
            margin: 0;
            font-size: 2.4rem;
            letter-spacing: -0.01em;
        }}
        .subtle {{
            color: var(--muted);
            margin: 0;
        }}
        .metrics {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
            gap: 1rem;
            margin-bottom: 2rem;
        }}
        .metric-card {{
            padding: 1rem;
            background: var(--card);
            border-radius: 0.9rem;
            border: 1px solid rgba(249, 168, 212, 0.2);
            box-shadow: inset 0 0 1px rgba(255, 255, 255, 0.2);
        }}
        .metric-card h3 {{
            margin: 0;
            font-size: 0.8rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: var(--muted);
        }}
        .metric-card p {{
            margin: 0.4rem 0 0;
            font-size: 1.7rem;
            font-weight: 600;
        }}
        .stack {{
            display: flex;
            flex-direction: column;
            gap: 1.5rem;
            margin-bottom: 2rem;
        }}
        .card {{
            background: var(--card);
            border-radius: 1.1rem;
            padding: 1.1rem 1.4rem;
            box-shadow: 0 30px 60px rgba(15, 23, 42, 0.45);
            border: 1px solid rgba(244, 114, 182, 0.15);
            backdrop-filter: blur(10px);
        }}
        .card h2 {{
            margin-top: 0;
            letter-spacing: -0.02em;
        }}
        .table-scroll {{
            overflow-x: auto;
            width: 100%;
            padding-bottom: 0.5rem;
        }}
        .table-scroll::-webkit-scrollbar {{
            height: 6px;
        }}
        .table-scroll::-webkit-scrollbar-thumb {{
            background: rgba(249, 168, 212, 0.5);
            border-radius: 999px;
        }}
        .data-table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 0.9rem;
            min-width: 600px;
        }}
        .data-table th,
        .data-table td {{
            border-bottom: 1px solid rgba(255, 255, 255, 0.08);
            padding: 0.5rem 0.6rem;
        }}
        .data-table th {{
            text-align: left;
            color: var(--muted);
            font-weight: 600;
            text-transform: uppercase;
            font-size: 0.75rem;
            letter-spacing: 0.04em;
        }}
        .data-table tr:nth-child(even) td {{
            background: rgba(255, 255, 255, 0.02);
        }}
        .data-table tr:hover td {{
            background: rgba(244, 114, 182, 0.15);
        }}
        select {{
            background: rgba(15, 15, 30, 0.8);
            color: var(--text);
            border: 1px solid rgba(255, 255, 255, 0.25);
            border-radius: 0.5rem;
            padding: 0.4rem 0.8rem;
            margin-bottom: 0.8rem;
        }}
        .select-row {{
            display: flex;
            gap: 0.6rem;
            flex-wrap: wrap;
            margin-bottom: 0.8rem;
        }}
        .chart {{
            min-height: 320px;
        }}
        .muted {{
            color: var(--muted);
        }}
        .recommendations {{
            list-style: disc;
            padding-left: 1.5rem;
            line-height: 1.5;
        }}
        .recommendations li {{
            margin-bottom: 0.5rem;
        }}
        footer {{
            margin-top: 2rem;
            color: var(--muted);
            font-size: 0.85rem;
            text-align: center;
        }}
        @media (max-width: 640px) {{
            body {{
                padding: 1rem;
                display: block;
            }}
            .page {{
                width: 100%;
            }}
            .hero {{
                padding: 1.1rem;
            }}
        }}
    </style>
</head>
<body>
    <div class="page">
        <header class="hero">
            <h1>💖 Caitlin's Auto EDA Tool-ey</h1>
            <p class="subtle">✨ Exploring <strong>{escape(dataset_name)}</strong> with pretty visuals, scrollable stats, and smart suggestions.</p>
        </header>

        <section class="metrics">
            <div class="metric-card"><h3>Rows 🌷</h3><p>{general_info.get("rows", "—")}</p></div>
            <div class="metric-card"><h3>Columns 💐</h3><p>{general_info.get("columns", "—")}</p></div>
            <div class="metric-card"><h3>Duplicates 💞</h3><p>{general_info.get("duplicated_rows", "—")}</p></div>
            <div class="metric-card"><h3>Memory (MB) 🪞</h3><p>{general_info.get("memory_mb", "—")}</p></div>
        </section>

        <section class="stack">
            <div class="card">
                <h2>🌸 Column Overview</h2>
                {column_table_html}
            </div>
            <div class="card">
                <h2>💅 Numeric Summary</h2>
                {numeric_summary_html}
            </div>
            <div class="card">
                <h2>🩷 Missingness</h2>
                {missing_html}
            </div>
        </section>

        <section class="stack">
            <div class="card">
                <h2>💠 Numeric Distribution</h2>
                <select id="histogram-select"></select>
                <div id="histogram-chart" class="chart"></div>
            </div>
            <div class="card">
                <h2>💞 Numeric Relationship</h2>
                <div class="select-row">
                    <select id="scatter-x"></select>
                    <select id="scatter-y"></select>
                </div>
                <div id="scatter-chart" class="chart"></div>
            </div>
            <div class="card">
                <h2>🌺 Categorical Breakdown</h2>
                <select id="categorical-select"></select>
                <div id="categorical-chart" class="chart"></div>
            </div>
        </section>

        <section class="stack">
            <div class="card">
                <h2>🧁 Sample Rows</h2>
                {sample_html}
            </div>
            <div class="card">
                <h2>💡 Recommendations</h2>
                {recommendations_html}
            </div>
        </section>

        <footer>
            Served locally. Stop the server with Ctrl+C when you are finished.
        </footer>
    </div>

    <script id="chart-data" type="application/json">{chart_json}</script>
    <script>
        const chartData = JSON.parse(document.getElementById("chart-data").textContent || "{{}}");

        function renderHistogram(column) {{
            const target = document.getElementById("histogram-chart");
            if (!chartData.histograms || !chartData.histograms[column]) {{
                target.innerHTML = "<p class='muted'>Not enough numeric data to plot.</p>";
                return;
            }}
            const data = chartData.histograms[column];
            Plotly.newPlot(target, [{{
                x: data.bin_centres,
                y: data.counts,
                type: "bar",
                marker: {{color: "#f472b6"}},
            }}], {{
                template: "plotly_dark",
                margin: {{t: 30, r: 10, l: 40, b: 40}},
                xaxis: {{title: column}},
                yaxis: {{title: "Frequency"}},
            }}, {{displayModeBar: false}});
        }}

        function renderScatter(xCol, yCol) {{
            const target = document.getElementById("scatter-chart");
            const sample = chartData.numericSample;
            if (!sample || !sample.rows.length) {{
                target.innerHTML = "<p class='muted'>Need at least two numeric columns.</p>";
                return;
            }}
            const xIndex = sample.columns.indexOf(xCol);
            const yIndex = sample.columns.indexOf(yCol);
            if (xIndex === -1 || yIndex === -1 || xIndex === yIndex) {{
                target.innerHTML = "<p class='muted'>Choose two different numeric columns.</p>";
                return;
            }}
            const x = [];
            const y = [];
            sample.rows.forEach(row => {{
                if (row[xIndex] !== null && row[yIndex] !== null) {{
                    x.push(row[xIndex]);
                    y.push(row[yIndex]);
                }}
            }});
            Plotly.newPlot(target, [{{
                x, y,
                mode: "markers",
                marker: {{color: "#fb7185", size: 7, opacity: 0.75}},
            }}], {{
                template: "plotly_dark",
                margin: {{t: 30, r: 10, l: 40, b: 40}},
                xaxis: {{title: xCol}},
                yaxis: {{title: yCol}},
            }}, {{displayModeBar: false}});
        }}

        function renderCategorical(column) {{
            const target = document.getElementById("categorical-chart");
            if (!chartData.categorical || !chartData.categorical[column]) {{
                target.innerHTML = "<p class='muted'>No categorical breakdown available.</p>";
                return;
            }}
            const series = chartData.categorical[column];
            Plotly.newPlot(target, [{{
                x: series.map(item => item.category),
                y: series.map(item => item.count),
                type: "bar",
                marker: {{color: "#f9a8d4"}},
            }}], {{
                template: "plotly_dark",
                margin: {{t: 30, r: 10, l: 40, b: 80}},
                xaxis: {{title: column}},
                yaxis: {{title: "Count"}},
            }}, {{displayModeBar: false}});
        }}

        function initialiseSelections() {{
            const histogramSelect = document.getElementById("histogram-select");
            const scatterX = document.getElementById("scatter-x");
            const scatterY = document.getElementById("scatter-y");
            const categoricalSelect = document.getElementById("categorical-select");

            const histogramKeys = chartData.histograms ? Object.keys(chartData.histograms) : [];
            if (!histogramKeys.length) {{
                histogramSelect.disabled = true;
                document.getElementById("histogram-chart").innerHTML = "<p class='muted'>No numeric columns found.</p>";
            }} else {{
                histogramKeys.forEach((key, index) => {{
                    const option = document.createElement("option");
                    option.value = key;
                    option.textContent = key;
                    histogramSelect.appendChild(option);
                    if (index === 0) {{
                        histogramSelect.value = key;
                    }}
                }});
                histogramSelect.addEventListener("change", () => renderHistogram(histogramSelect.value));
                renderHistogram(histogramSelect.value);
            }}

            const numericColumns = chartData.numericSample ? chartData.numericSample.columns : [];
            if (!numericColumns || numericColumns.length < 2) {{
                scatterX.disabled = true;
                scatterY.disabled = true;
                document.getElementById("scatter-chart").innerHTML = "<p class='muted'>Need at least two numeric columns.</p>";
            }} else {{
                numericColumns.forEach((key, index) => {{
                    const optionX = document.createElement("option");
                    optionX.value = key;
                    optionX.textContent = key;
                    scatterX.appendChild(optionX);
                    const optionY = optionX.cloneNode(true);
                    scatterY.appendChild(optionY);
                    if (index === 0) scatterX.value = key;
                    if (index === 1) scatterY.value = key;
                }});
                scatterX.addEventListener("change", () => renderScatter(scatterX.value, scatterY.value));
                scatterY.addEventListener("change", () => renderScatter(scatterX.value, scatterY.value));
                renderScatter(scatterX.value, scatterY.value);
            }}

            const categoricalKeys = chartData.categorical ? Object.keys(chartData.categorical) : [];
            if (!categoricalKeys.length) {{
                categoricalSelect.disabled = true;
                document.getElementById("categorical-chart").innerHTML = "<p class='muted'>No categorical columns detected.</p>";
            }} else {{
                categoricalKeys.forEach((key, index) => {{
                    const option = document.createElement("option");
                    option.value = key;
                    option.textContent = key;
                    categoricalSelect.appendChild(option);
                    if (index === 0) {{
                        categoricalSelect.value = key;
                    }}
                }});
                categoricalSelect.addEventListener("change", () => renderCategorical(categoricalSelect.value));
                renderCategorical(categoricalSelect.value);
            }}
        }}

        initialiseSelections();
    </script>
</body>
</html>"""


def serve_dashboard(
    csv_path: Path,
    *,
    host: str,
    port: int,
    sample_size: int,
    top_categories: int,
) -> None:
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    df = pd.read_csv(csv_path)
    analysis = analyse_dataframe(
        df,
        dataset_name=csv_path.name,
        sample_size=sample_size,
        top_categories=top_categories,
    )

    column_table_html = _column_overview_table(analysis["column_summaries"])
    numeric_summary_html = _frame_to_html(analysis["numeric_summary"])
    missing_html = _frame_to_html(analysis["missing_summary"])
    sample_html = _frame_to_html(analysis["sample_rows"])
    chart_payload = build_chart_payload(df)
    html_content = render_dashboard_html(
        analysis["general_info"],
        column_table_html,
        numeric_summary_html,
        missing_html,
        sample_html,
        analysis.get("recommendations") or [],
        chart_payload,
    ).encode("utf-8")

    class DashboardHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 (BaseHTTPRequestHandler API)
            if self.path in ("/", "/index.html"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_content)))
                self.end_headers()
                self.wfile.write(html_content)
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A003 (matching base signature)
            return  # Silence default logging

    class ThreadedTCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
        allow_reuse_address = True

    with ThreadedTCPServer((host, port), DashboardHandler) as httpd:
        address = f"http://{host}:{port}"
        print(f"Auto EDA dashboard available at {address}")
        print("Press Ctrl+C to stop.")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nStopping dashboard...")


def main(argv: Optional[Iterable[str]] = None) -> None:
    args = parse_args(argv)
    serve_dashboard(
        Path(args.csv_path).expanduser(),
        host=args.host,
        port=args.port,
        sample_size=args.sample_size,
        top_categories=args.top_categories,
    )


if __name__ == "__main__":
    main()
