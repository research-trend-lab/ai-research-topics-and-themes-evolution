"""
Build a category x year count matrix from the classified papers CSV.

Input CSV must have columns: "Published Date" and "Category_IDs"
(Category_IDs is a stringified list like "[3, 12, 15]").

Output CSV format:
    category,2015,2016,...,2025
    Computer Vision,10,...

A paper is multi-label, so it is counted once under EACH of its category IDs.

Usage:
    python category_yearly_counts.py \
        --input papers_categorized.csv \
        --map category_map.json \
        --output yearly_counts.csv
"""

import argparse
import ast
import json
import re

import pandas as pd

DATE_COL = "Published Date"
IDS_COL = "Category_IDs"


def parse_ids(value):
    """Parse the Category_IDs cell into a list of ints. Robust to odd formats."""
    if isinstance(value, list):
        raw = value
    else:
        s = str(value).strip()
        if not s or s.lower() in {"nan", "none", "[]"}:
            return []
        try:
            raw = ast.literal_eval(s)          # handles "[3, 12, 15]"
            if not isinstance(raw, (list, tuple)):
                raw = [raw]
        except (ValueError, SyntaxError):
            raw = re.findall(r"-?\d+", s)       # fallback: pull out any integers
    ids = []
    for x in raw:
        try:
            ids.append(int(x))
        except (ValueError, TypeError):
            continue
    return ids


def parse_year(value):
    """Extract a 4-digit year from the Published Date cell."""
    dt = pd.to_datetime(value, errors="coerce")
    if pd.notna(dt):
        return int(dt.year)
    m = re.search(r"(19|20)\d{2}", str(value))  # fallback for non-standard dates
    return int(m.group(0)) if m else None


def build_matrix(input_path, map_path, output_path):
    with open(map_path, "r", encoding="utf-8") as f:
        category_map = {int(k): str(v) for k, v in json.load(f).items()}

    df = pd.read_csv(input_path)
    for col in (DATE_COL, IDS_COL):
        if col not in df.columns:
            raise ValueError(
                f"Column '{col}' not found. Available: {list(df.columns)}"
            )

    # Explode papers into (year, category_id) pairs
    records = []
    skipped = 0
    for _, row in df.iterrows():
        year = parse_year(row[DATE_COL])
        if year is None:
            skipped += 1
            continue
        # de-dupe ids within a paper so a repeated id isn't double-counted
        for cid in set(parse_ids(row[IDS_COL])):
            records.append((cid, year))

    if not records:
        raise ValueError("No (category, year) pairs were produced. Check inputs.")

    pairs = pd.DataFrame(records, columns=["category_id", "year"])

    # Count -> pivot to category_id x year
    counts = (
        pairs.groupby(["category_id", "year"])
        .size()
        .unstack(fill_value=0)
        .sort_index(axis=1)  # year columns ascending
    )

    # Fill the full contiguous year range so no year is missing
    all_years = range(int(counts.columns.min()), int(counts.columns.max()) + 1)
    counts = counts.reindex(columns=all_years, fill_value=0)

    # Map ids -> names; keep every category from the map (zero rows included)
    counts = counts.reindex(sorted(category_map), fill_value=0)
    counts.insert(0, "category", [category_map[i] for i in counts.index])
    counts = counts.reset_index(drop=True)

    # rename year columns to plain strings for a clean header
    counts.columns = ["category"] + [str(c) for c in counts.columns[1:]]

    counts.to_csv(output_path, index=False)

    print(f"Rows (categories): {len(counts)}")
    print(f"Year span: {min(all_years)}-{max(all_years)}")
    if skipped:
        print(f"Skipped {skipped} rows with an unparseable date.")
    print(f"Saved -> {output_path}\n")
    print(counts.to_string(index=False))
    return counts


def main():
    parser = argparse.ArgumentParser(
        description="Yearly count of each category from classified papers."
    )
    parser.add_argument("--input", required=False, default="papers_categorized.csv", help="Classified papers CSV")
    parser.add_argument("--map", required=False, default="category_map.json", help="category_map.json")
    parser.add_argument("--output", default="yearly_counts.csv")
    args = parser.parse_args()
    build_matrix(args.input, args.map, args.output)


if __name__ == "__main__":
    main()