"""Build a small end-to-end test setup: sample corpus + sample config.

Creates:
  data/raw/sample.csv          random sample of the full corpus (stratified by
                               nothing - plain random, so all years appear)
  configs/sample.yaml          copy of the base config pointed at the sample,
                               with outputs redirected to outputs/sample/ and
                               the OpenAI API for the per-document stages

Usage:
    python -m research_themes.scripts.make_sample_config [--rows 2000] [--base configs/arxiv_csai.yaml]
"""

import argparse
import os

import pandas as pd
import yaml


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", type=int, default=2000)
    p.add_argument("--base", default="configs/arxiv_csai.yaml")
    p.add_argument("--out", default="configs/sample.yaml")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    with open(args.base, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    full = pd.read_csv(cfg["source"]["raw_csv"])
    n = min(args.rows, len(full))
    sample = full.sample(n=n, random_state=args.seed)
    os.makedirs("data/raw", exist_ok=True)
    sample.to_csv("data/raw/sample.csv", index=False)
    print(f"Wrote data/raw/sample.csv ({n} rows, random seed {args.seed})")

    cfg["source"]["name"] = cfg["source"].get("name", "corpus") + "_sample"
    cfg["source"]["raw_csv"] = "data/raw/sample.csv"
    cfg["source"]["clean_csv"] = "data/processed/sample_clean.csv"
    cfg["paths"]["output_dir"] = "outputs/sample"
    cfg["paths"]["figures_dir"] = "outputs/sample_figures"

    # A small corpus needs smaller clusters and a smaller taxonomy.
    cfg.setdefault("modeling", {}).setdefault("hdbscan", {})["min_cluster_size"] = 15
    cfg["llm"].setdefault("discovery", {})["num_categories"] = 8

    # Per-document stages run through the OpenAI API so the sample run works
    # on any machine (the vLLM backend needs Linux with an NVIDIA GPU).
    cfg["llm"]["backend"] = "openai"
    cfg["llm"]["base_url"] = None
    # The full-corpus config gives these stages their own backend (Batch API,
    # vLLM); the sample run uses the plain live API for both.
    for stage in ["classification", "keywords"]:
        cfg["llm"][stage]["model"] = "gpt-5.6-luna"
        cfg["llm"][stage]["backend"] = "openai"
    # gpt-5.6-luna reasons before it answers, so the 50-token limit that suits
    # Qwen for keywords would leave no room for the answer itself.
    cfg["llm"]["keywords"]["max_tokens"] = 2000
    cfg["llm"]["keywords"]["reasoning_effort"] = "low"

    os.makedirs("outputs/sample", exist_ok=True)
    os.makedirs("outputs/sample_figures", exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)

    with open(args.out, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    print(f"Wrote {args.out} (outputs -> outputs/sample)")


if __name__ == "__main__":
    main()
