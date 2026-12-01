"""Per-document keyword extraction (local, unattended).

Same prompt, cleaning, and chunk/resume behavior as
notebooks/keyword_extraction.ipynb, but backend-agnostic: the LLM is chosen
in the config (OpenAI API, Ollama running llama/qwen, a vLLM server, or
in-process vLLM on a GPU box).

Usage:
    python -m research_themes.keywords.run_extraction --config configs/arxiv_csai.yaml
"""

import argparse
import glob
import os

import pandas as pd

from research_themes.config import load_config, add_config_arg
from research_themes.llm.backends import make_backend

SYSTEM_PROMPT = (
    "You are an expert academic indexer. Extract ONLY the 3 to 7 absolute main "
    "keywords or key-phrases that capture the primary topic and primary "
    "methodology of the text. Ignore secondary findings, generic terms (like "
    "'analysis', 'paper', or 'study'), and tangential variables. Provide the "
    "output entirely in lowercase, separated ONLY by commas. Do not include "
    "bullet points, numbers, introductory remarks, or any meta-text. Return "
    "only the raw keywords."
)


def clean_keywords(raw):
    """Lowercase, take first line, split on commas, de-dupe, drop empties."""
    raw = (raw or "").strip()
    first_line = raw.splitlines()[0] if raw else ""
    seen, out = set(), []
    for part in first_line.split(","):
        kw = part.strip().lower()
        if kw and kw not in seen:
            seen.add(kw)
            out.append(kw)
    return ", ".join(out)


def run(cfg):
    src = cfg["source"]
    out_dir = cfg["paths"]["output_dir"]
    stage = cfg["llm"]["keywords"]

    input_csv = src["raw_csv"]
    text_col = src["text_col"]
    max_chars = stage.get("max_abstract_chars", 6000)
    chunk_size = stage.get("chunk_size", 1000)

    chunks_dir = os.path.join(out_dir, "keyword_chunks")
    final_path = os.path.join(out_dir, "final_keywords.csv")
    os.makedirs(chunks_dir, exist_ok=True)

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
        texts = chunk[text_col].fillna("").tolist()
        messages = [
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Abstract: {(t or '')[:max_chars]}"},
            ]
            for t in texts
        ]
        replies = backend.generate(messages)

        chunk = chunk.copy()
        chunk["extracted_keywords"] = [clean_keywords(r) for r in replies]
        chunk.to_csv(chunk_file, index=False)
        print(f"OK - saved chunk {idx + 1}.")

    print("Compiling all chunks ...")
    files = sorted(
        glob.glob(os.path.join(chunks_dir, "processed_chunk_*.csv")),
        key=lambda x: int(os.path.basename(x).split("_")[-1].split(".")[0]),
    )
    combined = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    combined.to_csv(final_path, index=False)
    print(f"Saved -> {final_path}")

    # A reasoning model given too small a max_tokens returns nothing at all;
    # fail loudly instead of leaving a file of blanks for later stages.
    empty = combined["extracted_keywords"].fillna("").astype(str).str.strip().eq("").sum()
    print(f"{len(combined) - empty} of {len(combined)} abstracts have keywords.")
    if len(combined) and empty == len(combined):
        raise SystemExit(
            "Every abstract came back without keywords. If the model is a "
            "reasoning model, raise llm.keywords.max_tokens in the config, "
            f"then delete {chunks_dir} and run this stage again.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_arg(parser)
    args = parser.parse_args()
    run(load_config(args.config))


if __name__ == "__main__":
    main()
