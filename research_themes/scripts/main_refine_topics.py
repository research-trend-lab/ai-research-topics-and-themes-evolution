import argparse

from research_themes.config import load_config, add_config_arg
from research_themes.topic_refinement.refiner import refine_topics


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--corpus_name", default=None)
    add_config_arg(parser)

    args = parser.parse_args()
    cfg = load_config(args.config)

    refine_topics(
        input_path=args.input,
        output_path=args.output,
        corpus_name=args.corpus_name,
        llm_cfg=cfg.get("llm", {}),
    )


if __name__ == "__main__":
    main()
