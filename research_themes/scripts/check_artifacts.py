"""Pass/fail checklist of pipeline artifacts (same idea as the notebook's
final cell). Exits nonzero if any expected artifact is missing, so it works
as the last step of `make quicktest` / CI.

Usage:
    python -m research_themes.scripts.check_artifacts [--config configs/sample.yaml] [--skip-analysis]
"""

import argparse
import os
import sys

from research_themes.config import load_config, add_config_arg


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_config_arg(p)
    p.add_argument("--skip-analysis", action="store_true",
                   help="Do not require results_convergence/lifecycle/bursts")
    args = p.parse_args()
    cfg = load_config(args.config)

    out = cfg["paths"]["output_dir"]
    figs = cfg["paths"]["figures_dir"]

    checks = [
        ("Clean corpus",                cfg["source"]["clean_csv"]),
        ("Topics (raw BERTopic)",       f"{out}/topics.csv"),
        ("Topic assignments",           f"{out}/data_with_topics.csv"),
        ("Topics over time",            f"{out}/dtm_topics_over_time.csv"),
        ("Refined topics (output 1)",   f"{out}/refined_topics.csv"),
        ("Theme taxonomy (output 2)",   f"{out}/category_map.json"),
        ("Taxonomy descriptions",       f"{out}/category_descriptions.json"),
        ("Papers classified",           f"{out}/papers_categorized.csv"),
        ("Extracted keywords",          f"{out}/final_keywords.csv"),
        ("Theme x year counts",         f"{out}/theme_trends.csv"),
        ("Keyword x year counts",       f"{out}/keyword_trends.csv"),
        ("Yearly paper counts",         f"{out}/data_yearly_counts.csv"),
        ("Figure: category trend",      f"{figs}/global_category_trend.html"),
        ("Figure: category proportion", f"{figs}/global_category_proportion.html"),
        ("Figure: keyword trends",      f"{figs}/global_keyword_trends.html"),
    ]
    if not args.skip_analysis:
        checks += [
            ("Convergence analysis",    f"{out}/results_convergence"),
            ("Lifecycle analysis",      f"{out}/results_lifecycle"),
            ("Keyword bursts",          f"{out}/results_bursts"),
        ]

    missing = 0
    print(f"\nArtifact checklist ({cfg['_config_path']}):")
    for label, path in checks:
        ok = os.path.exists(path)
        missing += (not ok)
        print(f"  {'OK ' if ok else '-- '} {label:28s} {path}")

    if missing:
        print(f"\n{missing} artifact(s) missing.")
        sys.exit(1)
    print("\nAll artifacts present - pipeline works end to end.")


if __name__ == "__main__":
    main()
