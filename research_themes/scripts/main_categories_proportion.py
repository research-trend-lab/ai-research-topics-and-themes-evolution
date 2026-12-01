import argparse

from research_themes.graph.category_proportion import \
    build_and_save_category_proportion_html


def main():

    parser = argparse.ArgumentParser(
        description="Build a category-proportion dashboard from a wide category-year CSV."
    )
    parser.add_argument("--input", required=True,
                        help="Wide category-year counts CSV")
    parser.add_argument("--output", default="category_proportion.html",
                        help="Output HTML file for the category-proportion dashboard")
    args = parser.parse_args()
    build_and_save_category_proportion_html(args.input, args.output)


if __name__ == "__main__":
    main()
