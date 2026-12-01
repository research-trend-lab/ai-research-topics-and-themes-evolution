"""Draw the two manual-validation samples: classification and keywords.

Reads the pipeline's real outputs (papers_categorized.csv,
final_keywords.csv) and writes two spreadsheets ready for manual review:

    outputs/validation/validation_classification.csv  (200 papers by default)
    outputs/validation/validation_keywords.csv         (100 abstracts by default)

Each row gets empty judgment columns to fill in by hand. For every assigned
theme, write its link to the paper in theme_N_link_type: direct (a main
subject of the paper), indirect (related but not a main subject) or none
(wrong). Set missed_primary_topic to 1 when the assigned themes miss the
paper's main topic. score_validation.py turns the filled sheet into
precision figures.

Each run draws a genuinely random sample (no fixed seed), matching how a
validation sample should be reported: "N examples were randomly sampled,"
not a specific draw someone could have picked deliberately. Existing
output files are never overwritten without --force, so a half-filled
sheet is still safe from an accidental rerun; --seed is available if you
ever want a specific draw reproducible on purpose.

Usage (from the repo root):
    python -m research_themes.scripts.validation.make_validation_samples
    python -m research_themes.scripts.validation.make_validation_samples --classification-n 300 --force
"""

import argparse
import os

import pandas as pd

REPO_DIR = os.getcwd()
GLOBAL_DIR = os.path.join(REPO_DIR, "outputs", "global")
VALIDATION_DIR = os.path.join(REPO_DIR, "outputs", "validation")

PAPERS_CATEGORIZED = os.path.join(GLOBAL_DIR, "papers_categorized.csv")
FINAL_KEYWORDS = os.path.join(GLOBAL_DIR, "final_keywords.csv")

CLASSIFICATION_OUT = os.path.join(VALIDATION_DIR, "validation_classification.csv")
KEYWORDS_OUT = os.path.join(VALIDATION_DIR, "validation_keywords.csv")

def sample_classification(n, seed=None):
    papers = pd.read_csv(PAPERS_CATEGORIZED)
    sample = papers.sample(n=n, random_state=seed).reset_index(drop=True)

    rows = []
    for _, row in sample.iterrows():
        themes = [t.strip() for t in str(row["Category_Names"]).split(",") if t.strip()]
        out_row = {
            "paper_index": len(rows),
            "title": row["Title"],
            "abstract": row["Abstract"],
            "assigned_themes": row["Category_Names"],
            "missed_primary_topic": 0,
        }
        # one empty judgment column per assigned theme, in order
        for i, theme in enumerate(themes, start=1):
            out_row[f"theme_{i}_name"] = theme
            out_row[f"theme_{i}_link_type"] = ""
        rows.append(out_row)

    return pd.DataFrame(rows)


def sample_keywords(n, seed=None):
    papers = pd.read_csv(FINAL_KEYWORDS)
    sample = papers.sample(n=n, random_state=seed).reset_index(drop=True)

    rows = []
    for _, row in sample.iterrows():
        keywords = [k.strip() for k in str(row["extracted_keywords"]).split(",") if k.strip()]
        rows.append({
            "abstract_index": len(rows),
            "title": row["Title"],
            "abstract": row["Abstract"],
            "extracted_keywords": row["extracted_keywords"],
            "keywords_total_count": len(keywords),
            "keywords_relevant_count": "",
            "primary_topic_captured": "",
            "has_ungrounded_keyword": "",
        })

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classification-n", type=int, default=200)
    parser.add_argument("--keywords-n", type=int, default=100)
    parser.add_argument("--seed", type=int, default=None,
                        help="Optional: fix this to make the draw reproducible on "
                             "purpose. Default is a genuine random sample each run.")
    parser.add_argument("--force", action="store_true",
                        help="Overwrite existing sheets instead of refusing to touch them")
    args = parser.parse_args()

    os.makedirs(VALIDATION_DIR, exist_ok=True)

    if os.path.exists(CLASSIFICATION_OUT) and not args.force:
        print(f"{CLASSIFICATION_OUT} already exists, skipping (use --force to overwrite)")
    else:
        table = sample_classification(args.classification_n, args.seed)
        table.to_csv(CLASSIFICATION_OUT, index=False)
        print(f"Wrote {len(table)} papers -> {CLASSIFICATION_OUT}")

    if os.path.exists(KEYWORDS_OUT) and not args.force:
        print(f"{KEYWORDS_OUT} already exists, skipping (use --force to overwrite)")
    else:
        table = sample_keywords(args.keywords_n, args.seed)
        table.to_csv(KEYWORDS_OUT, index=False)
        print(f"Wrote {len(table)} abstracts -> {KEYWORDS_OUT}")

    print("\nOpen the CSVs in a spreadsheet app and fill in the judgment columns.")


if __name__ == "__main__":
    main()
