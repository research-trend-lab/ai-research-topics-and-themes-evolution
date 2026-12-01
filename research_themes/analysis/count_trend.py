"""
Build the keyword x year count matrix from LLM-extracted keywords.

Input: the per-paper keywords CSV produced by notebooks/keyword_extraction.ipynb
(columns include "Published Date" and "extracted_keywords", comma-separated).

Output CSV (wide, sorted by total frequency):
    keyword,2015,2016,...,2025
    large language models,0,0,...,8456

Usage:
    python -m research_themes.analysis.count_trend --input final_keywords.csv --output keyword_trends.csv
"""

import argparse

import pandas as pd

START_YEAR = 2015
END_YEAR = 2025


def build_keyword_trends(input_path, output_path,
                         start_year=START_YEAR, end_year=END_YEAR):
    df = pd.read_csv(input_path)

    # Extract the year from the Published Date
    df["year"] = pd.to_datetime(df["Published Date"], errors="coerce").dt.year

    # Drop rows with no date or no keywords
    df = df.dropna(subset=["year", "extracted_keywords"])
    df["year"] = df["year"].astype(int)

    # Explode keywords into one row per (keyword, year)
    records = []
    for _, row in df.iterrows():
        keywords = [k.strip().lower() for k in str(row["extracted_keywords"]).split(",") if k.strip()]
        for kw in keywords:
            records.append((kw, row["year"]))

    kw_df = pd.DataFrame(records, columns=["keyword", "year"])

    # Count occurrences per keyword per year
    counts = kw_df.groupby(["keyword", "year"]).size().reset_index(name="count")

    # Pivot into the wide format
    pivot = counts.pivot(index="keyword", columns="year", values="count").fillna(0).astype(int)

    # Ensure all years exist as columns, in order
    years = list(range(start_year, end_year + 1))
    pivot = pivot.reindex(columns=years, fill_value=0)

    # Sort keywords by total frequency (most common first)
    pivot["__total__"] = pivot.sum(axis=1)
    pivot = pivot.sort_values("__total__", ascending=False).drop(columns="__total__")

    pivot.to_csv(output_path)
    print(pivot.head(20))
    print(f"Saved -> {output_path}")
    return pivot


def main():
    p = argparse.ArgumentParser(description="Keyword x year count matrix from extracted keywords.")
    p.add_argument("--input", default="final_keywords.csv", help="Per-paper extracted keywords CSV")
    p.add_argument("--output", default="keyword_trends.csv")
    p.add_argument("--start-year", type=int, default=START_YEAR)
    p.add_argument("--end-year", type=int, default=END_YEAR)
    args = p.parse_args()
    build_keyword_trends(args.input, args.output, args.start_year, args.end_year)


if __name__ == "__main__":
    main()
