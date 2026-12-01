"""Score a hand-reviewed theme-assignment sheet.

Each assigned theme in the sheet carries a reviewer judgment in
theme_N_link_type: direct, indirect or none. This prints

    strict precision   direct / all judged labels
    lenient precision  (direct + indirect) / all judged labels

with 95% confidence intervals from a bootstrap over papers (labels of the
same paper are resampled together), and the share of papers whose main
topic the assigned themes missed.

Usage (from the repo root):
    python -m research_themes.scripts.validation.score_validation \\
        outputs/validation/validation_theme_assignments.csv
"""

import argparse

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sheet")
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    sheet = pd.read_csv(args.sheet)
    links = sheet.filter(regex=r"^theme_\d+_link_type$")
    links = links.apply(lambda col: col.astype("string").str.strip().str.lower())

    direct = (links == "direct").sum(axis=1).to_numpy()
    indirect = (links == "indirect").sum(axis=1).to_numpy()
    wrong = (links == "none").sum(axis=1).to_numpy()
    total = direct + indirect + wrong

    rng = np.random.default_rng(args.seed)
    draws = rng.integers(0, len(sheet), size=(args.resamples, len(sheet)))

    print(f"{len(sheet)} papers, {total.sum()} judged labels "
          f"({direct.sum()} direct, {indirect.sum()} indirect, {wrong.sum()} none)")
    for name, hits in [("strict ", direct), ("lenient", direct + indirect)]:
        point = 100 * hits.sum() / total.sum()
        boot = 100 * hits[draws].sum(axis=1) / total[draws].sum(axis=1)
        low, high = np.percentile(boot, [2.5, 97.5])
        print(f"{name} precision: {point:.1f}%  [{low:.1f}, {high:.1f}]")

    if "missed_primary_topic" in sheet.columns:
        missed = int(pd.to_numeric(sheet["missed_primary_topic"], errors="coerce").fillna(0).sum())
        print(f"main topic missed: {missed} of {len(sheet)} papers")


if __name__ == "__main__":
    main()
