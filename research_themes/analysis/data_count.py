"""
Count papers per year (2015-2025) and draw a bar chart.

Usage:
    python yearly_paper_counts.py --input papers.csv \
        --out-csv year_counts.csv --out-png year_counts.png
"""

import argparse

import pandas as pd
import matplotlib.pyplot as plt

START_YEAR = 2015
END_YEAR = 2025
DATE_COL = "Published Date"


def build(input_path, out_csv, out_png, start_year=START_YEAR, end_year=END_YEAR):
    df = pd.read_csv(input_path)

    # Extract year from the Published Date column.
    year = pd.to_datetime(df[DATE_COL], errors="coerce").dt.year

    # Count per year, then reindex to the full range (missing -> 0).
    counts = (
        year.value_counts()
        .reindex(range(start_year, end_year + 1), fill_value=0)
        .sort_index()
    )

    out = counts.rename_axis("Year").reset_index(name="Count")
    out.to_csv(out_csv, index=False)
    print(f"Saved counts -> {out_csv}")
    print(out.to_string(index=False))

    # Bar chart
    # No title (the caption carries it) and no "Year" axis label (the tick
    # labels are years); type sized to read at the journal's body size.
    plt.figure(figsize=(8, 4.2))
    bars = plt.bar(out["Year"].astype(str), out["Count"], color="#4C72B0")
    plt.bar_label(bars, padding=3, fontsize=12, labels=[f"{c:,}" for c in out["Count"]])
    plt.ylabel("Number of papers", fontsize=16)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=13)
    plt.gca().yaxis.set_major_formatter(plt.matplotlib.ticker.FuncFormatter(lambda v, _: f"{int(v):,}"))
    plt.gca().spines[["top", "right"]].set_visible(False)
    plt.margins(y=0.08)
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()
    print(f"Saved chart -> {out_png}")


def main():
    p = argparse.ArgumentParser(description="Per-year paper counts + bar chart.")
    p.add_argument("--input", required=True, help="Papers CSV")
    p.add_argument("--out-csv", default="data_yearly_counts.csv")
    p.add_argument("--out-png", default="data_yearly_counts.png")
    p.add_argument("--start-year", type=int, default=START_YEAR)
    p.add_argument("--end-year", type=int, default=END_YEAR)
    args = p.parse_args()
    build(args.input, args.out_csv, args.out_png, args.start_year, args.end_year)


if __name__ == "__main__":
    main()