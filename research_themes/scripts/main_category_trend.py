import argparse

from research_themes.graph.category_trend import build_and_save_category_trend_html




def main():
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--counts_path", required=True)
    parser.add_argument("--output_path", required=True)

    args = parser.parse_args()

    build_and_save_category_trend_html(
        counts_path=args.counts_path,
        output_path=args.output_path,
    )


if __name__ == "__main__":
    main()
