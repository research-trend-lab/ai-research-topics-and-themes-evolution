import argparse

from research_themes.topic_modeling.dtm import run_dtm


def main():
    parser = argparse.ArgumentParser(
        description="Topic x year frequencies from per-document topic assignments "
                    "(no trained model needed)."
    )
    parser.add_argument("--input", required=True,
                        help="data_with_topics.csv (per-document topic + date)")
    parser.add_argument("--topics", required=True,
                        help="topics.csv (for the Words column)")
    parser.add_argument("--output", required=True, help="Output CSV path")
    parser.add_argument("--date-col", default="Published Date")
    parser.add_argument("--topic-col", default="topic")

    args = parser.parse_args()

    run_dtm(
        input_path=args.input,
        topics_path=args.topics,
        output_path=args.output,
        date_col=args.date_col,
        topic_col=args.topic_col,
    )


if __name__ == "__main__":
    main()
