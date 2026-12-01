import argparse

from research_themes.graph import build_keyword_trend_html


def main():
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--keyword_path", required=True)
    parser.add_argument("--output_path", required=True)

    args = parser.parse_args()

    build_keyword_trend_html(
        keyword_path=args.keyword_path,
        output_path=args.output_path,
    )


if __name__ == "__main__":
    main()
