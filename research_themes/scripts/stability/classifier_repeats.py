"""Classifier stability, step 1: classify one fixed sample several times.

The taxonomy never changes and the same model repeats the same job, so any
disagreement between repeats is classifier noise. Each repeat assigns every
paper its single most relevant theme and writes one label file;
analyze_stability.py then reports the pairwise adjusted Rand index.

The sample is drawn once (fixed seed) and saved, so every repeat, and any
other model you add later, sees the identical papers.

Usage (from the repo root):
    python -m research_themes.scripts.stability.classifier_repeats --model gpt-5.6-luna
    python -m research_themes.scripts.stability.classifier_repeats --model qwen2.5:7b --base-url http://localhost:11434/v1
"""

import argparse
import json
import os
import re

import pandas as pd

from research_themes.config import load_config
from research_themes.llm.backends import OpenAICompatBackend

REPO_DIR = os.getcwd()
STABILITY_DIR = os.path.join(REPO_DIR, "outputs", "stability")
REPEATS_DIR = os.path.join(STABILITY_DIR, "classifier_repeats")

PROMPT_TEMPLATE = """You are an expert in AI research-paper topic classification.
You are given a paper's title and abstract. Assign it to exactly ONE category, the single most relevant one.

Categories:
{category_list}

RULES:
- Return ONLY one category ID (an integer)
- Choose the single dominant theme
- DO NOT return names, DO NOT invent IDs

Return JSON ONLY: {{ "category": 3 }}"""


def model_tag(model_name):
    """Turn a model name into something safe for a filename."""
    return model_name.lower().replace(":", "-").replace("/", "-")


def build_category_list(taxonomy_dir):
    """Read the taxonomy (names and, when present, descriptions)."""
    with open(os.path.join(taxonomy_dir, "category_map.json"), encoding="utf-8") as f:
        id_to_name = {int(k): str(v) for k, v in json.load(f).items()}

    descriptions = {}
    desc_path = os.path.join(taxonomy_dir, "category_descriptions.json")
    if os.path.exists(desc_path):
        with open(desc_path, encoding="utf-8") as f:
            descriptions = {int(k): str(v) for k, v in json.load(f).items()}

    lines = []
    for cat_id in sorted(id_to_name):
        line = f"{cat_id}. {id_to_name[cat_id]}"
        if cat_id in descriptions:
            line = line + ": " + descriptions[cat_id]
        lines.append(line)
    return id_to_name, "\n".join(lines)


def parse_category_id(reply, id_to_name):
    """Pull the category id out of the model's reply; 0 (Other) on failure."""
    if reply:
        match = re.search(r'"category"\s*:\s*(\d+)', reply)
        if match is None:
            match = re.search(r"\b(\d+)\b", reply)
        if match is not None:
            cat_id = int(match.group(1))
            if cat_id in id_to_name:
                return cat_id
    return 0


def load_sample(config, sample_size, seed):
    """Return the fixed sample, drawing and saving it on the first run."""
    sample_path = os.path.join(STABILITY_DIR, "sample_papers.csv")
    if os.path.exists(sample_path):
        return pd.read_csv(sample_path)
    papers = pd.read_csv(config["source"]["raw_csv"])
    sample = papers.sample(n=sample_size, random_state=seed).reset_index(drop=True)
    sample.to_csv(sample_path, index=False)
    return sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=os.path.join(REPO_DIR, "configs", "arxiv_csai.yaml"))
    parser.add_argument("--model", required=True,
                        help="Model name, e.g. gpt-5.6-luna or qwen2.5:7b")
    parser.add_argument("--base-url", default=None,
                        help="OpenAI-compatible endpoint, e.g. http://localhost:11434/v1 for Ollama")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--sample-size", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    args = parser.parse_args()

    config = load_config(args.config)
    source = config["source"]
    os.makedirs(REPEATS_DIR, exist_ok=True)

    sample = load_sample(config, args.sample_size, args.seed)
    print(f"Sample: {len(sample)} papers")

    id_to_name, category_list = build_category_list(config["paths"]["output_dir"])
    system_prompt = PROMPT_TEMPLATE.format(category_list=category_list)

    titles = sample[source["title_col"]].fillna("").tolist()
    abstracts = sample[source["text_col"]].fillna("").astype(str).str[:4000].tolist()
    messages = [
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Title:\n{title}\n\nAbstract:\n{abstract}"},
        ]
        for title, abstract in zip(titles, abstracts)
    ]

    tag = model_tag(args.model)
    for repeat_number in range(1, args.repeats + 1):
        output_path = os.path.join(REPEATS_DIR, f"labels_{tag}_rep{repeat_number}.csv")
        if os.path.exists(output_path):
            print(f"[{tag} rep {repeat_number}] labels file exists, skipping")
            continue

        # max_tokens is generous because reasoning models spend output
        # tokens on internal reasoning before the short JSON reply.
        backend = OpenAICompatBackend(
            model=args.model,
            base_url=args.base_url,
            api_key=os.environ.get(args.api_key_env),
            max_tokens=2000,
            workers=config["llm"].get("workers", 8),
        )

        print(f"[{tag} rep {repeat_number}] classifying {len(messages)} papers ...")
        replies = backend.generate(messages)

        rows = []
        for paper_number, reply in enumerate(replies):
            cat_id = parse_category_id(reply, id_to_name)
            rows.append({
                "paper": paper_number,
                "category_id": cat_id,
                "category_name": id_to_name.get(cat_id, "?"),
            })
        pd.DataFrame(rows).to_csv(output_path, index=False)
        print(f"[{tag} rep {repeat_number}] saved -> {output_path}")

    print("\nDone. Next: themes stability")


if __name__ == "__main__":
    main()
