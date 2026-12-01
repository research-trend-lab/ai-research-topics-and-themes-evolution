"""Load the pipeline settings file (YAML).

Every stage script accepts --config <path> (default configs/arxiv_csai.yaml)
and reads source columns, paths, and LLM settings from it, so pointing the
pipeline at a new data source means writing a new config file, not editing code.
"""

import os
import sys

import yaml
from dotenv import load_dotenv

# Loading the config is every stage's first step, so pick up .env here once
# (OPENAI_API_KEY etc.) instead of per-script.
load_dotenv()

DEFAULT_CONFIG = "configs/arxiv_csai.yaml"


def load_config(path=None):
    # Stage output is usually piped through tee into a log. Python
    # block-buffers a pipe, so without this nothing shows up until exit.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    path = path or os.environ.get("PIPELINE_CONFIG", DEFAULT_CONFIG)
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_config_path"] = path
    return cfg


def add_config_arg(parser):
    parser.add_argument(
        "--config",
        default=None,
        help=f"Pipeline settings YAML (default: $PIPELINE_CONFIG or {DEFAULT_CONFIG})",
    )
    return parser
