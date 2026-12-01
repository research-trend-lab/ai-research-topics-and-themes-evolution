"""Per-document multi-label theme classification (local, unattended).

Backend-agnostic: the LLM is chosen in the config (OpenAI API or Batch API,
Ollama running llama/qwen, a vLLM server, or in-process vLLM on a GPU box).
Work is done in chunks and resumes after an interruption.

Taxonomy comes from category_map.json + category_descriptions.json - never
hardcoded.

Usage:
    python -m research_themes.classification.run_classification --config configs/arxiv_csai.yaml
"""

import argparse
import glob
import json
import os
import re

import pandas as pd

from research_themes.config import load_config, add_config_arg
from research_themes.llm.backends import make_backend

OTHER_ID = 0
OTHER_LABEL = "Other / General"


def load_taxonomy(map_path, desc_path):
    with open(map_path, encoding="utf-8") as f:
        raw_map = json.load(f)
    with open(desc_path, encoding="utf-8") as f:
        raw_desc = json.load(f)
    cmap = {int(k): str(v) for k, v in raw_map.items()}
    cdesc = {int(k): str(v) for k, v in raw_desc.items()}
    cmap.setdefault(OTHER_ID, OTHER_LABEL)
    return cmap, cdesc


def category_block(cmap, cdesc):
    return "\n\n".join(
        f"{k}. {cmap[k]}\nDescription: {cdesc.get(k, '')}"
        for k in sorted(cmap, key=lambda x: (x == OTHER_ID, x))
    )


def system_prompt(cmap, cdesc):
    return f"""You are an expert in AI research-paper topic classification.
You are given a paper's title and abstract. Assign it to ALL relevant categories below.

Categories:
{category_block(cmap, cdesc)}

RULES:
- Return ONLY category IDs (integers)
- A paper can belong to MULTIPLE categories
- Return 1-4 MOST relevant categories, prefer FEWER strong matches
- DO NOT return names, DO NOT invent IDs

Return JSON ONLY: {{ "categories": [1, 5, 6] }}"""


def model_stamp(stage):
    """Identify a classification configuration: the model plus any reasoning
    setting that changes its answers. Settings at their defaults are left
    out so the stamp for a plain model is just its name."""
    parts = [stage["model"]]
    for key in ("enable_thinking", "reasoning_effort"):
        if stage.get(key):
            parts.append(f"{key}={stage[key]}")
    return " ".join(parts)


def parse_categories(raw, cmap):
    """Parse model output into a validated list of category IDs."""
    if not raw:
        return [OTHER_ID]
    # Reasoning models put their working in a <think> block before the
    # answer. Ollama strips it; a raw vLLM call does not, and the braces
    # inside it would confuse the JSON search below.
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.S).strip()
    if not raw:
        return [OTHER_ID]
    try:
        ids = json.loads(raw).get("categories", [])
    except Exception:
        m = re.search(r"\{.*\}", raw, re.S)
        try:
            ids = json.loads(m.group(0)).get("categories", [])
        except Exception:
            # Near-JSON with a mismatched bracket, e.g. {"categories":[5,6}]}.
            # Some models produce this a third of the time without reasoning;
            # the ids are still unambiguous, so read them off directly rather
            # than filing the paper under Other.
            m = re.search(r'categories"?\s*:\s*\[([^\]\}]*)', raw)
            if not m:
                return [OTHER_ID]
            ids = re.findall(r"\d+", m.group(1))
    valid = []
    for i in ids:
        try:
            i = int(i)
            if i in cmap:
                valid.append(i)
        except (ValueError, TypeError):
            continue
    return valid or [OTHER_ID]


def run(cfg):
    src = cfg["source"]
    out_dir = cfg["paths"]["output_dir"]
    stage = cfg["llm"]["classification"]

    input_csv = src["raw_csv"]
    title_col = src.get("title_col")
    text_col = src["text_col"]
    max_chars = stage.get("max_abstract_chars", 4000)
    chunk_size = stage.get("chunk_size", 3000)

    chunks_dir = os.path.join(out_dir, "category_chunks")
    final_path = os.path.join(out_dir, "papers_categorized.csv")
    os.makedirs(chunks_dir, exist_ok=True)

    # Chunks are reused to survive an interrupted run, but only when they
    # came from the same model with the same reasoning settings. Without
    # this check a leftover chunk from a different configuration is silently
    # kept, and the run appears to succeed while returning the earlier
    # configuration's answers.
    stamp_path = os.path.join(chunks_dir, "MODEL.txt")
    model_name = model_stamp(stage)
    previous = None
    if os.path.exists(stamp_path):
        with open(stamp_path, encoding="utf-8") as f:
            previous = f.read().strip()
    if previous is not None and previous != model_name:
        stale = [f for f in os.listdir(chunks_dir) if f.startswith("processed_chunk_")]
        print(f"Chunks were written by {previous}, not {model_name}; "
              f"discarding {len(stale)} of them.")
        for name in stale:
            os.remove(os.path.join(chunks_dir, name))
    with open(stamp_path, "w", encoding="utf-8") as f:
        f.write(model_name + "\n")

    cmap, cdesc = load_taxonomy(
        os.path.join(out_dir, "category_map.json"),
        os.path.join(out_dir, "category_descriptions.json"),
    )
    sys_prompt = system_prompt(cmap, cdesc)
    backend = make_backend(cfg["llm"], stage,
                           state_dir=os.path.join(chunks_dir, "batch_state"))

    print(f"Loading {input_csv} ...")
    df = pd.read_csv(input_csv)
    chunks = [df[i:i + chunk_size] for i in range(0, len(df), chunk_size)]
    print(f"{len(df)} rows in {len(chunks)} chunks of {chunk_size}.")

    for idx, chunk in enumerate(chunks):
        chunk_file = os.path.join(chunks_dir, f"processed_chunk_{idx}.csv")
        if os.path.exists(chunk_file):
            print(f"-> Chunk {idx + 1}/{len(chunks)} already exists. Skipping.")
            continue

        print(f"Processing chunk {idx + 1}/{len(chunks)} ...")
        titles = chunk[title_col].fillna("").tolist() if title_col else [""] * len(chunk)
        texts = chunk[text_col].fillna("").tolist()
        messages = [
            [
                {"role": "system", "content": sys_prompt},
                {"role": "user",
                 "content": f"Title:\n{(t or '').strip()}\n\nAbstract:\n{(a or '').strip()[:max_chars]}"},
            ]
            for t, a in zip(titles, texts)
        ]
        replies = backend.generate(messages)

        chunk = chunk.copy()
        ids_list = [parse_categories(r, cmap) for r in replies]
        chunk["Category_IDs"] = ids_list
        chunk["Category_Names"] = [", ".join(cmap[i] for i in ids) for ids in ids_list]
        chunk.to_csv(chunk_file, index=False)
        print(f"OK - saved chunk {idx + 1}.")

    print("Compiling all chunks ...")
    files = sorted(
        glob.glob(os.path.join(chunks_dir, "processed_chunk_*.csv")),
        key=lambda x: int(os.path.basename(x).split("_")[-1].split(".")[0]),
    )
    pd.concat([pd.read_csv(f) for f in files], ignore_index=True) \
        .to_csv(final_path, index=False)
    print(f"Saved -> {final_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_arg(parser)
    args = parser.parse_args()
    run(load_config(args.config))


if __name__ == "__main__":
    main()
