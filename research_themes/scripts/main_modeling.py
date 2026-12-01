"""Local BERTopic topic modeling, cross-platform.

Model, device, and clustering parameters come from the config's modeling
section; device auto-detects CUDA / MPS / CPU so the same command runs on
Linux, Windows, and macOS. The Colab notebook (topic_modeling.ipynb)
remains the free-GPU alternative with its own CUDA setup.

Usage:
    python -m research_themes.scripts.main_modeling --mode global \
        --input data/processed/cs.AI_clean.csv --output outputs/global \
        [--config configs/arxiv_csai.yaml]
"""

import argparse

from research_themes.config import load_config, add_config_arg


def initialize_models(modeling_cfg):
    # Imported here so the CLI (--help, config errors) works even before the
    # ML stack is installed; only an actual run needs these packages.
    from sentence_transformers import SentenceTransformer
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.feature_extraction import text
    from bertopic.representation import KeyBERTInspired

    from research_themes.topic_modeling.device import resolve_device

    device = resolve_device(modeling_cfg.get("device", "auto"))

    embedding_model = SentenceTransformer(
        modeling_cfg.get("embedding_model", "BAAI/bge-large-en-v1.5"),
        device=device,
    )

    vec = modeling_cfg.get("vectorizer", {})
    vectorizer_model = CountVectorizer(
        stop_words=list(text.ENGLISH_STOP_WORDS),
        ngram_range=(1, vec.get("ngram_max", 2)),
        min_df=vec.get("min_df", 3),
    )

    representation_model = KeyBERTInspired()

    return embedding_model, vectorizer_model, representation_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--mode", required=True, choices=["global"])
    parser.add_argument("--output", required=True)
    add_config_arg(parser)

    args = parser.parse_args()

    cfg = load_config(args.config)
    modeling_cfg = cfg.get("modeling", {})

    embedding_model, vectorizer_model, representation_model = \
        initialize_models(modeling_cfg)

    if args.mode == "global":
        from research_themes.topic_modeling.global_model import run_global_model

        run_global_model(
            args.input,
            embedding_model,
            vectorizer_model,
            representation_model,
            args.output,
            text_col=modeling_cfg.get("clean_text_col", "clean_text"),
            umap_cfg=modeling_cfg.get("umap", {}),
            hdbscan_cfg=modeling_cfg.get("hdbscan", {}),
        )


if __name__ == "__main__":
    main()
