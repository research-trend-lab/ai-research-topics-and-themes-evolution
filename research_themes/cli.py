"""The `themes` command: one entry point for every pipeline stage.

Every stage reads the same settings YAML, so running the pipeline on a new
corpus means writing one config file and calling the same commands:

    themes init --out configs/my_corpus.yaml    # write a starter config
    themes run  --config configs/my_corpus.yaml # every stage, in order

or one stage at a time (themes preprocess, themes topics, ...). Run
`themes --help` for the list. Paths in the config are relative to the
directory you run the command from.
"""

import argparse
import os
import shutil
import subprocess
import sys

from research_themes.config import DEFAULT_CONFIG, load_config

PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
PACKAGE_PARENT = os.path.dirname(PACKAGE_DIR)


def run_module(module, args, cwd=None):
    """Run one stage module in a child process and stop on failure."""
    command = [sys.executable, "-m", module] + [str(a) for a in args]
    print(f"\n>>> {module} {' '.join(str(a) for a in args)}")
    # Make the package importable from any working directory, whether it
    # was pip-installed or is being run straight from a clone.
    env = dict(os.environ)
    env["PYTHONPATH"] = PACKAGE_PARENT + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(command, cwd=cwd, env=env)
    if result.returncode != 0:
        raise SystemExit(f"\nStage failed: {module} (exit {result.returncode})")


class Paths:
    """Every file location the stages share, derived from the config."""

    def __init__(self, config_path):
        config = load_config(config_path)
        self.config = os.path.abspath(config["_config_path"])
        self.raw = config["source"]["raw_csv"]
        self.clean = config["source"]["clean_csv"]
        self.text_col = config["source"].get("text_col", "Abstract")
        self.out = config["paths"]["output_dir"]
        self.figures = config["paths"]["figures_dir"]

    def o(self, name):
        return os.path.join(self.out, name)

    def f(self, name):
        return os.path.join(self.figures, name)


# ----------------------------------------------------------------------
# Stages
# ----------------------------------------------------------------------

def collect(p):
    run_module("research_themes.data_collection.arxiv_api", ["--config", p.config])


def preprocess(p):
    run_module("research_themes.scripts.main_preprocess",
               ["--input", p.raw, "--output", p.clean, "--text-col", p.text_col])


def topics(p):
    os.makedirs(p.out, exist_ok=True)
    run_module("research_themes.scripts.main_modeling",
               ["--mode", "global", "--input", p.clean, "--output", p.out,
                "--config", p.config])
    dtm(p)


def dtm(p):
    run_module("research_themes.scripts.main_dtm",
               ["--input", p.o("data_with_topics.csv"),
                "--topics", p.o("topics.csv"),
                "--output", p.o("dtm_topics_over_time.csv")])


def refine(p):
    run_module("research_themes.scripts.main_refine_topics",
               ["--input", p.o("topics.csv"), "--output", p.o("refined_topics.csv"),
                "--config", p.config])


def discover(p):
    # The discovery script reads and writes relative to the output directory.
    for mode in ["full", "categories-only"]:
        run_module("research_themes.theme_discovery.discover_category",
                   ["--mode", mode, "--config", p.config], cwd=p.out)


def classify(p):
    run_module("research_themes.classification.run_classification", ["--config", p.config])


def keywords(p):
    run_module("research_themes.keywords.run_extraction", ["--config", p.config])


def counts(p):
    os.makedirs(p.out, exist_ok=True)
    run_module("research_themes.analysis.category_taxonomy",
               ["--input", p.o("papers_categorized.csv"),
                "--map", p.o("category_map.json"),
                "--output", p.o("theme_trends.csv")])
    run_module("research_themes.analysis.count_trend",
               ["--input", p.o("final_keywords.csv"),
                "--output", p.o("keyword_trends.csv")])
    run_module("research_themes.analysis.data_count",
               ["--input", p.raw,
                "--out-csv", p.o("data_yearly_counts.csv"),
                "--out-png", p.o("data_yearly_counts.png")])


def figures(p):
    os.makedirs(p.figures, exist_ok=True)
    run_module("research_themes.scripts.main_category_trend",
               ["--counts_path", p.o("theme_trends.csv"),
                "--output_path", p.f("global_category_trend.html")])
    run_module("research_themes.scripts.main_categories_proportion",
               ["--input", p.o("theme_trends.csv"),
                "--output", p.f("global_category_proportion.html")])
    run_module("research_themes.scripts.main_keyword_trend",
               ["--keyword_path", p.o("keyword_trends.csv"),
                "--output_path", p.f("global_keyword_trends.html")])


def topic_figure(p):
    os.makedirs(p.figures, exist_ok=True)
    run_module("research_themes.scripts.main_graph",
               ["--dtm_path", p.o("dtm_topics_over_time.csv"),
                "--refined_path", p.o("refined_topics.csv"),
                "--output_path", p.f("global_topic_trends.html")])


def analyze(p):
    run_module("research_themes.analysis.theme_convergence",
               ["--papers", p.o("papers_categorized.csv"),
                "--catmap", p.o("category_map.json"),
                "--outdir", p.o("results_convergence")])
    run_module("research_themes.analysis.theme_lifecycle",
               ["--themes", p.o("theme_trends.csv"),
                "--outdir", p.o("results_lifecycle")])
    run_module("research_themes.analysis.keyword_bursts",
               ["--keywords", p.o("keyword_trends.csv"),
                "--outdir", p.o("results_bursts")])


def post(p):
    counts(p)
    figures(p)
    analyze(p)


def check(p, skip_analysis=False):
    args = ["--config", p.config]
    if skip_analysis:
        args.append("--skip-analysis")
    run_module("research_themes.scripts.check_artifacts", args)


def run_all(p):
    """Raw corpus CSV -> every artifact."""
    for stage in [preprocess, topics, refine, discover, classify, keywords, post]:
        stage(p)
    check(p)


def stability_repeats(p):
    run_module("research_themes.scripts.stability.classifier_repeats",
               ["--config", p.config,
                "--model", load_config(p.config)["llm"]["classification"]["model"]])


def stability(p):
    run_module("research_themes.scripts.stability.analyze_stability", [])


STAGES = {
    "collect": (collect, "Fetch papers from the arXiv API"),
    "preprocess": (preprocess, "Clean the raw corpus CSV"),
    "topics": (topics, "BERTopic topic model + topics over time"),
    "dtm": (dtm, "Topics over time only (topic model already run)"),
    "refine": (refine, "LLM topic labels and summaries"),
    "discover": (discover, "LLM theme taxonomy from the topics"),
    "classify": (classify, "Assign themes to every paper"),
    "keywords": (keywords, "Extract keywords from every abstract"),
    "counts": (counts, "Theme, keyword and paper counts per year"),
    "figures": (figures, "Interactive theme and keyword figures"),
    "topic-figure": (topic_figure, "Interactive topic trend figure"),
    "analyze": (analyze, "Convergence, lifecycle and burst analyses"),
    "post": (post, "counts + figures + analyze"),
    "run": (run_all, "Every stage from preprocess to analyze"),
    "check": (check, "Verify the expected output files exist"),
    "stability-repeats": (stability_repeats, "Classify a fixed sample 5 times"),
    "stability": (stability, "Mean pairwise ARI between the repeats"),
}


def init_config(out_path):
    if os.path.exists(out_path):
        raise SystemExit(f"{out_path} already exists; not overwriting.")
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    shutil.copy(os.path.join(PACKAGE_DIR, "default_config.yaml"), out_path)
    print(f"Wrote {out_path}. Edit the source and paths sections, then:\n"
          f"    themes run --config {out_path}")


def quicktest(rows):
    """End-to-end smoke test on a small random sample of the corpus."""
    run_module("research_themes.scripts.make_sample_config", ["--rows", rows])
    p = Paths("configs/sample.yaml")
    for stage in [preprocess, topics, refine, discover, classify, keywords,
                  counts, figures]:
        stage(p)
    check(p, skip_analysis=True)


def main():
    parser = argparse.ArgumentParser(
        prog="themes",
        description="Topic modeling + LLM theme analysis of a research corpus.")
    sub = parser.add_subparsers(dest="command", required=True)

    for name, (_, help_text) in STAGES.items():
        stage_parser = sub.add_parser(name, help=help_text)
        stage_parser.add_argument(
            "--config", default=None,
            help=f"Settings YAML (default: $PIPELINE_CONFIG or {DEFAULT_CONFIG})")

    init_parser = sub.add_parser("init", help="Write a starter config file")
    init_parser.add_argument("--out", default="configs/my_corpus.yaml")

    quick_parser = sub.add_parser(
        "quicktest", help="Smoke-test every stage on a small sample")
    quick_parser.add_argument("--rows", type=int, default=2000)

    args = parser.parse_args()
    if args.command == "init":
        init_config(args.out)
    elif args.command == "quicktest":
        quicktest(args.rows)
    else:
        STAGES[args.command][0](Paths(args.config))


if __name__ == "__main__":
    main()
