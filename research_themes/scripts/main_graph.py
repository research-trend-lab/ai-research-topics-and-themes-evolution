import argparse
from research_themes.graph import build_and_save_topic_trend_html

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dtm_path", required=True)
    parser.add_argument("--refined_path", required=True)
    parser.add_argument("--output_path", required=True)

    args = parser.parse_args()

    build_and_save_topic_trend_html(
        dtm_path=args.dtm_path,
        refined_path=args.refined_path,
        output_path=args.output_path
    )

if __name__ == "__main__":
    main()