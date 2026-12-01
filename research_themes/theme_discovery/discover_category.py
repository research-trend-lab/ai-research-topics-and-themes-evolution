import argparse
import math
import os
import glob
import json
import sys
import time
import re
from pathlib import Path

import pandas as pd
from openai import OpenAI
from openai import RateLimitError, APIError, APIConnectionError

# This script is usually run with cwd=outputs/global (its data paths are
# relative); bootstrap the repo root so package imports work regardless.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research_themes.llm.client import make_client

# =========================
# CONFIG (defaults; overridden from the settings YAML in main())
# =========================

client = make_client()


CSV_PATH = "topics.csv"

BATCH_DIR = "topic_batches"
BATCH_RESULTS_PATH = "batch_category_results.json"
FINAL_OUTPUT_PATH = "global_topic_categories.json"

MODEL_BATCH = "gpt-5.6-luna"
MODEL_MERGE = "gpt-5.6-luna"

# Number of substantive theme categories to discover ("Other / General" is
# added on top). Overridden from the settings YAML (llm.discovery.num_categories).
NUM_CATEGORIES = 20

# Choose ONE option:
USE_FIXED_BATCH_SIZE = True

# Option A: fixed batch size
BATCH_SIZE = 50

# Option B: exactly 10 batches
NUM_BATCHES = 10

MAX_OUTPUT_TOKENS_BATCH = 4000
MAX_OUTPUT_TOKENS_MERGE = 4000

SLEEP_BETWEEN_REQUESTS = 8
MAX_RETRIES = 5

# Change these if your CSV column names are different
TOPIC_COL = "Topic"
KEYWORDS_COL = "Representation"
DOCS_COL = "Representative_Docs"

# Reduces token usage
MAX_DOC_CHARS = 500
MAX_DOCS_PER_TOPIC = 5


# =========================
# PROMPTS
# =========================

BATCH_PROMPT = """
You are analyzing topics discovered from a BERTopic model
applied to research paper abstracts.

Input: Topic ID, top keywords, representative documents.

Task:
1. Examine the semantic content of the topics in this batch.
2. Group related topics into a SMALL number of broad thematic categories.
3. Produce between 5 and {num_categories} batch-level categories only.
4. Avoid overlapping categories; merge them together.

Important:
- These are intermediate categories.
- They will later be merged into approximately {num_categories} global categories.
- Do NOT create one category per topic.
- Do NOT create highly specific categories.
- Use broad categories suitable for longitudinal analysis.
- Use the CSV batch as the source of truth.
- Read the topic keywords and representative documents carefully.
- Do not simply cluster by keyword overlap; infer broader semantic themes.

Naming requirements:
- Use concise taxonomy-style category names.
- Use 2 to 5 words per category when possible.
- Avoid comma-separated lists.
- Avoid long phrases with many subthemes.
- Prefer established research-area names.
- Use "&" for concise paired concepts when appropriate.

Output only a valid JSON array of strings.
Do not include descriptions, explanations, numbering, markdown, or extra text.
"""

# MERGE_PROMPT_TEMPLATE = """
# You are analyzing topics discovered from a BERTopic model
# applied to research paper abstracts.

# You are given intermediate thematic categories generated from several
# smaller batches of topics.

# Input:
# {batch_categories_json}

# Task:
# Create a final global taxonomy with exactly 21 categories:
# - exactly 20 substantive thematic categories
# - plus exactly one final catch-all category named "Other / General"

# Taxonomy selection requirements:
# 1. Choose categories based on the strongest recurring themes in the input.
# 2. Prefer themes that appear across multiple batches or represent many topics.
# 3. Prefer categories that are stable and interpretable across multiple years.
# 4. Prefer categories that would be easy to assign future topics into.
# 5. Prefer categories that represent major research areas, not narrow subtopics.
# 6. Do not force any predefined category names.
# 7. Do not invent categories unsupported by the input.
# 8. Avoid creating both a broad category and one of its subcategories.
# 9. If two candidate categories differ mainly by specificity rather than theme,
#    keep the one whose level of abstraction is most consistent with the rest of
#    the taxonomy.
# 10. If a narrow theme is important but belongs naturally inside a broader theme,
#     merge it into the broader theme.
# 11. If a broad theme combines unrelated areas, split or rename it.
# 12. If two candidate categories describe the same area using different wording,
#     merge them.
# 13. Include exactly one category named "Other / General".
# 14. "Other / General" must be the 21st and final category.
# 15. Do not count "Other / General" as one of the 20 substantive categories.

# Level-of-abstraction rules:
# - Categories should be comparable in scope.
# - Avoid mixing very broad umbrella areas with very narrow subfields.
# - Avoid mixing method categories, application categories, and evaluation lenses
#   unless each one is strongly supported as a recurring major theme in the input.
# - A category should be kept only if it can plausibly contain multiple related
#   BERTopic topics, not just one isolated topic.
# - A category should be renamed or merged if it would be difficult to distinguish
#   from another category during topic assignment.

# Anti-fragmentation requirements:
# - Do not split a broad research dimension into multiple smaller categories
#   unless the input strongly shows that each smaller category is frequent,
#   independent, and comparable in scope to the other final categories.
# - If several candidate categories are related as subthemes of a broader
#   research dimension, merge them into a single broader category.
# - Prefer one broad category over several narrow categories when the narrow
#   categories would create overlap during topic assignment.
# - A final category should not be a technique, risk type, evaluation lens,
#   dataset setting, or application niche unless it appears as a major recurring
#   dimension across the input.
# - Before finalizing, identify candidate categories that are narrower than the
#   rest. Merge or rename them unless they are clearly supported as major
#   longitudinal dimensions.

# Generic-category avoidance:
# - Do not use vague umbrella labels such as categories that only mean
#   "applications", "methods", "systems", "models", or "research areas"
#   unless the label identifies a specific recurring theme.
# - A category name must be specific enough that a human annotator could decide
#   whether a BERTopic topic belongs there.
# - Do not create a generic application category if more specific application
#   categories already exist.
# - If several application areas are too small to stand alone, merge them into
#   one specific broader application category.
# - If an application category overlaps heavily with a method category, keep the
#   category whose evidence is stronger in the input and rename the other.
# - Do not create a second catch-all, miscellaneous, or leftover category besides
#   "Other / General".

# Naming requirements:
# - Use concise taxonomy-style labels.
# - Use 2 to 5 words per category when possible.
# - Prefer established research-area names when supported by the input.
# - Avoid long descriptive phrases.
# - Avoid comma-separated lists of many subthemes.
# - Use "&" only for closely related paired concepts.
# - Do not include descriptions.
# - Do not include examples.
# - Do not include numbering.
# - Do not include markdown.

# Quality check before final output:
# - Does the taxonomy reflect the strongest recurring themes in the input?
# - Are all categories supported by the intermediate batch categories?
# - Are any categories synonyms or near-synonyms?
# - Is any category clearly a subcategory of another?
# - Are any categories much narrower or broader than the others?
# - Is any category too vague to guide topic assignment?
# - Is any category mainly a leftover bucket other than "Other / General"?
# - Are there multiple application categories plus a generic application category?
#   If yes, remove or rename the generic one.
# - Would a human annotator understand the boundary between every pair of categories?
# - Would the categories remain interpretable across multiple years of research papers?
# - Could a future BERTopic topic be assigned to one category without ambiguity?
# - Does the final JSON array contain exactly 21 strings?
# - Are there exactly 20 substantive categories plus "Other / General"?
# - Is "Other / General" the final item?
# - Application-area categories should be grouped at a consistent level of abstraction: merge overlapping or narrow application domains unless each domain is strongly represented, independent, and useful as a separate longitudinal category.
# Output only a valid JSON array of exactly 21 category names.
# """

MERGE_PROMPT_TEMPLATE = """
You are analyzing BERTopic topics from research paper abstracts.

Input:
{batch_categories_json}

Task:
Create a final global taxonomy with exactly {num_plus_one} categories:
- {num_categories} substantive thematic categories
- 1 final catch-all category named exactly "Other / General"

Selection rules:
- Choose categories from the strongest recurring themes in the input.
- Prefer themes that appear across batches, represent many topics, and are stable for longitudinal analysis.
- Do not force predefined names or invent unsupported categories.
- Categories must be coherent, distinct, assignable, and similar in level of abstraction.
- Prefer major research areas over narrow subtopics.
- Avoid both broad categories and their subcategories appearing together.
- Merge synonyms, near-synonyms, and categories that mainly differ by specificity.
- Split or rename broad categories only when they combine unrelated themes.
- Do not create vague categories such as "AI Applications", "Methods", "Models", or "Research Areas".
- Do not create any second catch-all category besides "Other / General".
- Application-area categories should be grouped at a consistent level of abstraction: merge overlapping or narrow application domains unless each is strongly represented, independent, and useful as a separate longitudinal category.

Naming rules:
- Use concise taxonomy-style labels.
- Use 2 to 5 words when possible.
- Prefer established research-area names supported by the input.
- Avoid long phrases, descriptions, numbering, markdown, and comma-separated lists.
- Use "&" only for closely related paired concepts.

Before output, check:
- exactly {num_plus_one} strings total
- exactly {num_categories} substantive categories
- "Other / General" appears exactly once
- "Other / General" is the final item
- no category is vague, redundant, or clearly a subcategory of another

Output only a valid JSON array of exactly {num_plus_one} category names.
"""
# =========================
# HELPER FUNCTIONS
# =========================

def extract_json_array(text):
    """
    Extract a JSON array from model output.
    Handles accidental text around the JSON.
    """
    text = text.strip()

    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return parsed
    except json.JSONDecodeError:
        pass

    match = re.search(r"\[[\s\S]*\]", text)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, list):
                return parsed
        except json.JSONDecodeError:
            pass

    raise ValueError(f"Could not parse JSON array from response:\n{text}")


def call_openai_text(prompt, model, max_output_tokens):
    """
    Calls the model with a single user message via the Chat Completions
    API. Works against OpenAI directly, or any OpenAI-compatible server
    (e.g. Ollama), so discovery can run with a local model like Qwen just
    by setting llm.base_url in the settings YAML.
    Includes retries for rate limits and temporary API errors.
    """
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                max_completion_tokens=max_output_tokens,
            )

            text = (response.choices[0].message.content or "").strip()

            if not text:
                print("\nWARNING: Empty model response.")
                print("Full response object:")
                print(response.model_dump_json(indent=2))
                raise ValueError("Empty model response")

            return text

        except RateLimitError as e:
            wait_time = SLEEP_BETWEEN_REQUESTS * attempt
            print(f"Rate limit hit. Attempt {attempt}/{MAX_RETRIES}. Waiting {wait_time} seconds.")
            print(e)
            time.sleep(wait_time)

        except (APIError, APIConnectionError, ValueError) as e:
            wait_time = SLEEP_BETWEEN_REQUESTS * attempt
            print(f"API/response error: {e}")
            print(f"Attempt {attempt}/{MAX_RETRIES}. Waiting {wait_time} seconds.")
            time.sleep(wait_time)

    raise RuntimeError("OpenAI call failed after retries.")


def make_batch_prompt(csv_file_path):
    """
    Reads a batch CSV and inserts it into the prompt.
    """
    with open(csv_file_path, "r", encoding="utf-8") as f:
        csv_text = f.read()

    prompt = BATCH_PROMPT.replace("{num_categories}", str(NUM_CATEGORIES))
    return f"""
{prompt}

CSV batch:
{csv_text}
"""


# =========================
# STEP 1: LOAD AND COMPACT CSV
# =========================

def load_and_compact_csv():
    print("Reading CSV...")
    df = pd.read_csv(CSV_PATH)

    required_cols = [TOPIC_COL, KEYWORDS_COL, DOCS_COL]
    missing_cols = [col for col in required_cols if col not in df.columns]

    if missing_cols:
        raise ValueError(
            f"Missing required columns: {missing_cols}\n"
            f"Available columns are: {list(df.columns)}"
        )

    print(f"Original rows: {len(df)}")

    df[DOCS_COL] = df[DOCS_COL].astype(str).str.slice(0, MAX_DOC_CHARS)

    compact = (
        df.groupby(TOPIC_COL)
          .agg({
              KEYWORDS_COL: "first",
              DOCS_COL: lambda x: " || ".join(
                  x.dropna().astype(str).head(MAX_DOCS_PER_TOPIC)
              )
          })
          .reset_index()
    )

    print(f"Unique topics after compacting: {len(compact)}")

    return compact


# =========================
# STEP 2: CREATE BATCH FILES
# =========================

def create_batch_files(compact):
    os.makedirs(BATCH_DIR, exist_ok=True)

    # Clear old batch files
    for old_file in glob.glob(os.path.join(BATCH_DIR, "*.csv")):
        os.remove(old_file)

    batch_files = []

    if USE_FIXED_BATCH_SIZE:
        print(f"Creating batches with fixed batch size: {BATCH_SIZE}")

        for i in range(0, len(compact), BATCH_SIZE):
            batch = compact.iloc[i:i + BATCH_SIZE]
            batch_number = i // BATCH_SIZE + 1
            batch_file = os.path.join(
                BATCH_DIR,
                f"topics_batch_{batch_number:03d}.csv"
            )
            batch.to_csv(batch_file, index=False)
            batch_files.append(batch_file)
            print(f"Saved {batch_file} with {len(batch)} topics")

    else:
        print(f"Creating exactly {NUM_BATCHES} batches")

        batch_size = math.ceil(len(compact) / NUM_BATCHES)

        for i in range(NUM_BATCHES):
            start = i * batch_size
            end = min(start + batch_size, len(compact))
            batch = compact.iloc[start:end]

            if len(batch) == 0:
                continue

            batch_file = os.path.join(
                BATCH_DIR,
                f"topics_batch_{i + 1:03d}.csv"
            )
            batch.to_csv(batch_file, index=False)
            batch_files.append(batch_file)
            print(f"Saved {batch_file} with {len(batch)} topics")

    print(f"Total batches: {len(batch_files)}")

    print("\nBatch file sizes:")
    for batch_file in batch_files:
        size_kb = os.path.getsize(batch_file) / 1024
        print(f"{batch_file}: {size_kb:.1f} KB")

    return batch_files


# =========================
# STEP 3: PROCESS EACH BATCH
# =========================

def process_batches(batch_files):
    batch_results = []

    # Resume support
    if os.path.exists(BATCH_RESULTS_PATH):
        with open(BATCH_RESULTS_PATH, "r", encoding="utf-8") as f:
            batch_results = json.load(f)

    processed_files = {item["batch_file"] for item in batch_results}

    for idx, batch_file in enumerate(batch_files, start=1):
        if batch_file in processed_files:
            print(
                f"\nSkipping already processed batch "
                f"{idx}/{len(batch_files)}: {batch_file}"
            )
            continue

        print(f"\nProcessing batch {idx}/{len(batch_files)}: {batch_file}")

        batch_prompt = make_batch_prompt(batch_file)

        raw_text = call_openai_text(
            prompt=batch_prompt,
            model=MODEL_BATCH,
            max_output_tokens=MAX_OUTPUT_TOKENS_BATCH
        )

        print("Raw batch result:")
        print(raw_text)

        try:
            categories = extract_json_array(raw_text)
        except ValueError as e:
            error_file = batch_file.replace(".csv", "_raw_error.txt")
            with open(error_file, "w", encoding="utf-8") as f:
                f.write(raw_text)

            raise ValueError(
                f"Could not parse JSON for {batch_file}. "
                f"Raw output saved to {error_file}"
            ) from e

        batch_results.append({
            "batch_file": batch_file,
            "categories": categories
        })

        with open(BATCH_RESULTS_PATH, "w", encoding="utf-8") as f:
            json.dump(batch_results, f, indent=2, ensure_ascii=False)

        print(f"Saved progress to {BATCH_RESULTS_PATH}")

        time.sleep(SLEEP_BETWEEN_REQUESTS)

    return batch_results


# =========================
# STEP 4: FINAL MERGE
# =========================

def load_batch_results():
    if not os.path.exists(BATCH_RESULTS_PATH):
        raise FileNotFoundError(
            f"Cannot run merge-only because {BATCH_RESULTS_PATH} does not exist. "
            f"Run with --mode full first."
        )

    with open(BATCH_RESULTS_PATH, "r", encoding="utf-8") as f:
        batch_results = json.load(f)

    if not batch_results:
        raise ValueError(f"{BATCH_RESULTS_PATH} exists but contains no results.")

    print(f"Loaded {len(batch_results)} batch results from {BATCH_RESULTS_PATH}")

    return batch_results


def merge_batch_results(batch_results):
    print("\nMerging batch categories into final global categories...")

    batch_categories_json = json.dumps(
        batch_results,
        indent=2,
        ensure_ascii=False
    )

    merge_prompt = MERGE_PROMPT_TEMPLATE.format(
        batch_categories_json=batch_categories_json,
        num_categories=NUM_CATEGORIES,
        num_plus_one=NUM_CATEGORIES + 1,
    )

    raw_final = call_openai_text(
        prompt=merge_prompt,
        model=MODEL_MERGE,
        max_output_tokens=MAX_OUTPUT_TOKENS_MERGE
    )

    print("\nRaw final result:")
    print(raw_final)

    try:
        final_categories = extract_json_array(raw_final)
    except ValueError as e:
        with open("final_raw_error.txt", "w", encoding="utf-8") as f:
            f.write(raw_final)

        raise ValueError(
            "Could not parse final JSON. Raw output saved to final_raw_error.txt"
        ) from e

    # Ensure Other / General exists
    if "Other / General" not in final_categories:
        final_categories.insert(0, "Other / General")

    with open(FINAL_OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(final_categories, f, indent=2, ensure_ascii=False)

    print("\n--- FINAL GLOBAL CATEGORIES ---")
    print(json.dumps(final_categories, indent=2, ensure_ascii=False))

    print(f"\nSaved final categories to {FINAL_OUTPUT_PATH}")

    return final_categories


# =========================
# PIPELINE MODES
# =========================

def run_full_pipeline():
    """
    Runs:
    1. Load and compact CSV
    2. Create batches
    3. Process each batch
    4. Final merge
    """
    compact = load_and_compact_csv()
    batch_files = create_batch_files(compact)
    batch_results = process_batches(batch_files)
    final_categories = merge_batch_results(batch_results)

    return final_categories


def run_merge_only():
    """
    Runs only:
    1. Load existing batch_category_results.json
    2. Final merge
    """
    batch_results = load_batch_results()
    final_categories = merge_batch_results(batch_results)

    return final_categories


# =========================
# CONFIG (add near your other paths)
# =========================
CATEGORY_MAP_PATH = "category_map.json"
CATEGORY_DESC_PATH = "category_descriptions.json"
CATEGORY_PY_PATH = "category_taxonomy.py"   # optional: exact dict format you pasted

MODEL_DESC = MODEL_MERGE
MAX_OUTPUT_TOKENS_DESC = 4000

OTHER_LABEL = "Other / General"
INCLUDE_OTHER_DESCRIPTION = False  # your example has no description for id 0

DESCRIPTION_PROMPT_TEMPLATE = """
You are documenting a research-paper taxonomy derived from BERTopic topics.

You are given a JSON array of category names:
{category_names_json}

Task:
Write ONE concise description for each category name.

Description rules:
- One short sentence or fragment, roughly 6 to 14 words.
- Taxonomy/definition style, e.g. "Gradient methods, convex/non-convex optimization, convergence analysis."
- Describe the scope of the category so an annotator can assign topics to it.
- No category name repeated inside its own description.
- No numbering, markdown, or extra commentary.

Output only a valid JSON object mapping each EXACT category name to its description.
Use the category names exactly as provided as the keys.
Do not add, drop, rename, or reorder keys.
"""


# =========================
# HELPER: parse a JSON object from model output
# =========================
def extract_json_object(text):
    """Extract a JSON object from model output, tolerating surrounding text."""
    text = text.strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{[\s\S]*\}", text)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    raise ValueError(f"Could not parse JSON object from response:\n{text}")


# =========================
# STEP 5: BUILD CATEGORY MAP + DESCRIPTIONS
# =========================
def generate_category_files(final_categories=None):
    """
    Builds:
      - CATEGORY_MAP:          {id: name}  ("Other / General" -> 0, rest 1..N)
      - CATEGORY_DESCRIPTIONS: {id: description}  (descriptions via one GPT call)

    Writes category_map.json and category_descriptions.json.
    Returns (category_map, category_descriptions) with integer keys.
    """
    # Load from disk if not passed in
    if final_categories is None:
        if not os.path.exists(FINAL_OUTPUT_PATH):
            raise FileNotFoundError(
                f"{FINAL_OUTPUT_PATH} not found. Run the pipeline first "
                f"or pass final_categories explicitly."
            )
        with open(FINAL_OUTPUT_PATH, "r", encoding="utf-8") as f:
            final_categories = json.load(f)

    if not isinstance(final_categories, list) or not final_categories:
        raise ValueError("final_categories must be a non-empty list of strings.")

    # Deduplicate while preserving order, and separate the catch-all
    seen = set()
    substantive = []
    other_present = False
    for name in final_categories:
        name = str(name).strip()
        if not name or name in seen:
            continue
        seen.add(name)
        if name.lower() == OTHER_LABEL.lower():
            other_present = True
        else:
            substantive.append(name)

    # Build ID -> NAME map (substantive start at 1, Other / General is 0)
    category_map = {i + 1: name for i, name in enumerate(substantive)}
    if other_present or True:  # always guarantee a catch-all exists
        category_map[0] = OTHER_LABEL

    # Ask GPT for concise descriptions of the substantive categories
    print(f"\nGenerating descriptions for {len(substantive)} categories...")
    prompt = DESCRIPTION_PROMPT_TEMPLATE.format(
        category_names_json=json.dumps(substantive, ensure_ascii=False, indent=2)
    )
    raw_desc = call_openai_text(
        prompt=prompt,
        model=MODEL_DESC,
        max_output_tokens=MAX_OUTPUT_TOKENS_DESC,
    )
    print("\nRaw descriptions result:")
    print(raw_desc)

    try:
        desc_by_name = extract_json_object(raw_desc)
    except ValueError as e:
        with open("descriptions_raw_error.txt", "w", encoding="utf-8") as f:
            f.write(raw_desc)
        raise ValueError(
            "Could not parse descriptions JSON. "
            "Raw output saved to descriptions_raw_error.txt"
        ) from e

    # Map descriptions back to IDs, with a safe fallback if any name is missing
    category_descriptions = {}
    for cid, name in category_map.items():
        if cid == 0 and not INCLUDE_OTHER_DESCRIPTION:
            continue
        desc = desc_by_name.get(name)
        if desc is None and cid == 0:
            desc = "Miscellaneous or general topics not covered by other categories."
        if desc is None:
            print(f"WARNING: no description returned for '{name}'. Using placeholder.")
            desc = name
        category_descriptions[cid] = str(desc).strip()

    # Write JSON files (JSON keys are strings by spec)
    with open(CATEGORY_MAP_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {str(k): v for k, v in sorted(category_map.items())},
            f, indent=2, ensure_ascii=False,
        )
    with open(CATEGORY_DESC_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {str(k): v for k, v in sorted(category_descriptions.items())},
            f, indent=2, ensure_ascii=False,
        )

    print(f"\nSaved {CATEGORY_MAP_PATH} ({len(category_map)} entries)")
    print(f"Saved {CATEGORY_DESC_PATH} ({len(category_descriptions)} entries)")

    # Optional: also emit a .py file matching the exact dict format you pasted
    _write_category_py(category_map, category_descriptions)

    return category_map, category_descriptions


def _write_category_py(category_map, category_descriptions):
    """Write a Python module with CATEGORY_MAP and CATEGORY_DESCRIPTIONS dicts."""
    lines = ["# Auto-generated taxonomy\n\n", "# CATEGORY MAP (ID -> NAME)\n", "CATEGORY_MAP = {\n"]
    for cid in sorted(category_map, key=lambda k: (k == 0, k)):  # 1..N then 0 last
        lines.append(f"    {cid}: {json.dumps(category_map[cid], ensure_ascii=False)},\n")
    lines.append("}\n\n")

    lines += ["# CATEGORY DESCRIPTIONS (ID -> DESCRIPTION)\n", "CATEGORY_DESCRIPTIONS = {\n"]
    for cid in sorted(category_descriptions, key=lambda k: (k == 0, k)):
        lines.append(f"    {cid}: {json.dumps(category_descriptions[cid], ensure_ascii=False)},\n")
    lines.append("}\n")

    with open(CATEGORY_PY_PATH, "w", encoding="utf-8") as f:
        f.writelines(lines)
    print(f"Saved {CATEGORY_PY_PATH}")
# =========================
# CLI ENTRY POINT
# =========================

def apply_settings(config_path=None):
    """Read the settings YAML and override the client + per-step models."""
    global client, MODEL_BATCH, MODEL_MERGE, MODEL_DESC, NUM_CATEGORIES

    from research_themes.config import load_config

    path = config_path or str(REPO_ROOT / "configs" / "arxiv_csai.yaml")
    try:
        cfg = load_config(path)
    except FileNotFoundError:
        print(f"WARNING: settings file {path} not found; using built-in defaults.")
        return

    llm_cfg = cfg.get("llm", {})
    disc = llm_cfg.get("discovery", {})
    client = make_client(llm_cfg)
    MODEL_BATCH = disc.get("batch_model", MODEL_BATCH)
    MODEL_MERGE = disc.get("merge_model", MODEL_MERGE)
    MODEL_DESC = disc.get("desc_model", MODEL_MERGE)
    NUM_CATEGORIES = int(disc.get("num_categories", NUM_CATEGORIES))
    print(f"Models: batch={MODEL_BATCH} merge={MODEL_MERGE} desc={MODEL_DESC}")
    print(f"Target taxonomy size: {NUM_CATEGORIES} categories + Other / General")


def main():
    parser = argparse.ArgumentParser(
        description="Discover global topic categories from BERTopic outputs."
    )

    parser.add_argument(
        "--mode",
        choices=["full", "merge-only", "categories-only"],
        default="full",
        help=(
            "full = run batching and merge. "
            "merge-only = use existing batch_category_results.json and only run final merge. "
            "categories-only = only run the category discovery step."
        )
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Pipeline settings YAML (default: <repo>/configs/arxiv_csai.yaml)",
    )

    args = parser.parse_args()
    apply_settings(args.config)

    if args.mode == "full":
        run_full_pipeline()

    elif args.mode == "merge-only":
        run_merge_only()

    elif args.mode == "categories-only":
        generate_category_files()

if __name__ == "__main__":
    main()








































'''
# =========================
# STEP 1: LOAD AND COMPACT CSV
# =========================

print("Reading CSV...")
df = pd.read_csv(CSV_PATH)

required_cols = [TOPIC_COL, KEYWORDS_COL, DOCS_COL]
missing_cols = [col for col in required_cols if col not in df.columns]

if missing_cols:
    raise ValueError(
        f"Missing required columns: {missing_cols}\n"
        f"Available columns are: {list(df.columns)}"
    )

print(f"Original rows: {len(df)}")

df[DOCS_COL] = df[DOCS_COL].astype(str).str.slice(0, MAX_DOC_CHARS)

compact = (
    df.groupby(TOPIC_COL)
      .agg({
          KEYWORDS_COL: "first",
          DOCS_COL: lambda x: " || ".join(x.dropna().astype(str).head(MAX_DOCS_PER_TOPIC))
      })
      .reset_index()
)

print(f"Unique topics after compacting: {len(compact)}")


# =========================
# STEP 2: CREATE BATCH FILES
# =========================

os.makedirs(BATCH_DIR, exist_ok=True)

# Clear old batch files
for old_file in glob.glob(os.path.join(BATCH_DIR, "*.csv")):
    os.remove(old_file)

batch_files = []

if USE_FIXED_BATCH_SIZE:
    print(f"Creating batches with fixed batch size: {BATCH_SIZE}")

    for i in range(0, len(compact), BATCH_SIZE):
        batch = compact.iloc[i:i + BATCH_SIZE]
        batch_number = i // BATCH_SIZE + 1
        batch_file = os.path.join(BATCH_DIR, f"topics_batch_{batch_number:03d}.csv")
        batch.to_csv(batch_file, index=False)
        batch_files.append(batch_file)
        print(f"Saved {batch_file} with {len(batch)} topics")

else:
    print(f"Creating exactly {NUM_BATCHES} batches")

    batch_size = math.ceil(len(compact) / NUM_BATCHES)

    for i in range(NUM_BATCHES):
        start = i * batch_size
        end = min(start + batch_size, len(compact))
        batch = compact.iloc[start:end]

        if len(batch) == 0:
            continue

        batch_file = os.path.join(BATCH_DIR, f"topics_batch_{i + 1:03d}.csv")
        batch.to_csv(batch_file, index=False)
        batch_files.append(batch_file)
        print(f"Saved {batch_file} with {len(batch)} topics")

print(f"Total batches: {len(batch_files)}")

print("\nBatch file sizes:")
for batch_file in batch_files:
    size_kb = os.path.getsize(batch_file) / 1024
    print(f"{batch_file}: {size_kb:.1f} KB")


# =========================
# STEP 3: PROCESS EACH BATCH
# =========================

batch_results = []

# Resume support: load existing results if available
if os.path.exists(BATCH_RESULTS_PATH):
    with open(BATCH_RESULTS_PATH, "r", encoding="utf-8") as f:
        batch_results = json.load(f)

processed_files = {item["batch_file"] for item in batch_results}

for idx, batch_file in enumerate(batch_files, start=1):
    if batch_file in processed_files:
        print(f"\nSkipping already processed batch {idx}/{len(batch_files)}: {batch_file}")
        continue

    print(f"\nProcessing batch {idx}/{len(batch_files)}: {batch_file}")

    batch_prompt = make_batch_prompt(batch_file)

    raw_text = call_openai_text(
        prompt=batch_prompt,
        model=MODEL_BATCH,
        max_output_tokens=MAX_OUTPUT_TOKENS_BATCH
    )

    print("Raw batch result:")
    print(raw_text)

    try:
        categories = extract_json_array(raw_text)
    except ValueError as e:
        error_file = batch_file.replace(".csv", "_raw_error.txt")
        with open(error_file, "w", encoding="utf-8") as f:
            f.write(raw_text)
        raise ValueError(
            f"Could not parse JSON for {batch_file}. "
            f"Raw output saved to {error_file}"
        ) from e

    batch_results.append({
        "batch_file": batch_file,
        "categories": categories
    })

    with open(BATCH_RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(batch_results, f, indent=2, ensure_ascii=False)

    print(f"Saved progress to {BATCH_RESULTS_PATH}")

    time.sleep(SLEEP_BETWEEN_REQUESTS)


# =========================
# STEP 4: FINAL MERGE
# =========================

print("\nMerging batch categories into final global categories...")

batch_categories_json = json.dumps(batch_results, indent=2, ensure_ascii=False)

merge_prompt = MERGE_PROMPT_TEMPLATE.format(
    batch_categories_json=batch_categories_json
)

raw_final = call_openai_text(
    prompt=merge_prompt,
    model=MODEL_MERGE,
    max_output_tokens=MAX_OUTPUT_TOKENS_MERGE
)

print("\nRaw final result:")
print(raw_final)

try:
    final_categories = extract_json_array(raw_final)
except ValueError as e:
    with open("final_raw_error.txt", "w", encoding="utf-8") as f:
        f.write(raw_final)
    raise ValueError(
        "Could not parse final JSON. Raw output saved to final_raw_error.txt"
    ) from e

# Ensure Other / General exists
if "Other / General" not in final_categories:
    final_categories.insert(0, "Other / General")

# Optional: keep around 20 categories
# This does not force exactly 20; it preserves model result.
# You can inspect the result and adjust if needed.

with open(FINAL_OUTPUT_PATH, "w", encoding="utf-8") as f:
    json.dump(final_categories, f, indent=2, ensure_ascii=False)

print("\n--- FINAL GLOBAL CATEGORIES ---")
print(json.dumps(final_categories, indent=2, ensure_ascii=False))

print(f"\nSaved final categories to {FINAL_OUTPUT_PATH}")

'''













'''
CSV_PATH = "topics.csv"

PROMPT = """
You are analyzing topics discovered from a BERTopic model
applied to research paper abstracts.

Input: Topic ID, top keywords, representative documents.

Task:
1. Examine the semantic content of the topics.
2. Group related topics into thematic categories representing major dimensions.
3. Produce approximately 20 global categories that are semantically coherent,
   distinct from each other, and interpretable for longitudinal analysis.
4. Make one of the categories "Other / General".
5. Avoid overlapping categories.

Output only a JSON array of category names.
Do not include descriptions, explanations, numbering, markdown, or extra text.

Example output format:
[
  "Other / General",
  "Large Language Models (LLMs)",
]

Important:
- Use the CSV file as the source of truth.
- Read the topic keywords and representative documents carefully.
- Do not simply cluster by keyword overlap; infer broader semantic themes.
- Keep categories broad enough for longitudinal analysis.
"""

print("Uploading CSV...")
uploaded_file = client.files.create(
    file=open(CSV_PATH, "rb"),
    purpose="assistants"
)

print("Running analysis with Code Interpreter...")

response = client.responses.create(
    model="gpt-4.1",
    input=[
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": PROMPT},
                {"type": "input_file", "file_id": uploaded_file.id}
            ]
        }
    ],
    tools=[
        {
            "type": "code_interpreter",
            "container": {"type": "auto"}
        }
    ],
    max_output_tokens=1000
)

print("\n--- RESULT ---\n")
print(response.output_text)

with open("global_topic_categories.txt", "w", encoding="utf-8") as f:
    f.write(response.output_text)

print("\nSaved result to global_topic_categories.txt")
'''