"""Publish the large data files as GitHub Release assets.

The corpus and the per-paper outputs are far too big for the repository
itself (GitHub rejects files over 100 MB, and committing them would grow
the history by ~74 MB every time they are regenerated). Release assets
have a 2 GB per-file limit, live outside the git history, and can be
replaced without rewriting anything.

Requires the GitHub CLI, authenticated once:

    gh auth login

Then, from the repo root:

    python -m research_themes.scripts.release_data --list          # what would be uploaded
    python -m research_themes.scripts.release_data                 # create/update the release
    python -m research_themes.scripts.release_data --tag v1.1-data # a different tag

Assets already attached to the release are skipped, so an interrupted
upload can simply be re-run.
"""

import argparse
import os
import subprocess
import sys

REPO_DIR = os.getcwd()

DEFAULT_TAG = "v1.0-paper-data"
DEFAULT_TITLE = "Paper data files"
DEFAULT_NOTES = (
    "Large data files for the arXiv cs.AI trend analysis.\n\n"
    "These are kept out of the git history because of their size. The "
    "repository itself carries the code and every small artifact the "
    "paper cites (topics.csv, the theme taxonomy, the count matrices, "
    "and the analysis results).\n\n"
    "Of the files here, only the corpus is a true source; the others are "
    "reproducible from it with the code in this repository."
)

# Files to publish, in the order they are useful to a reader.
ASSETS = [
    ("outputs/dataset/arxiv_csai_themes_keywords.csv",
     "arXiv id, date, themes, keywords for every paper"),
    ("outputs/dataset/arxiv_csai_full.csv",
     "the same plus title, authors, abstract"),
    ("data/raw/cs.AI.csv",
     "the corpus: title, abstract, date for every paper"),
    ("outputs/global/papers_categorized.csv",
     "per-paper theme assignments (GPT-5.6 Luna)"),
    ("outputs/global/final_keywords.csv",
     "per-abstract extracted keywords"),
    ("outputs/global/data_with_topics.csv",
     "per-paper BERTopic topic assignments"),
]


def run(cmd, capture=False):
    """Run a command, returning stdout when capture is set."""
    result = subprocess.run(cmd, cwd=REPO_DIR, capture_output=capture, text=True)
    if result.returncode != 0 and capture:
        return ""
    if result.returncode != 0:
        raise SystemExit(f"command failed: {' '.join(cmd)}")
    return result.stdout if capture else ""


def human(path):
    size = os.path.getsize(path)
    return f"{size / (1024*1024):.0f} MB"


def existing_assets(tag):
    """Names of assets already attached to the release, if it exists."""
    out = run(["gh", "release", "view", tag, "--json", "assets",
               "-q", ".assets[].name"], capture=True)
    return set(line.strip() for line in out.splitlines() if line.strip())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default=DEFAULT_TAG)
    parser.add_argument("--title", default=DEFAULT_TITLE)
    parser.add_argument("--list", action="store_true",
                        help="Show what would be uploaded and exit")
    args = parser.parse_args()

    present = []
    for path, description in ASSETS:
        full = os.path.join(REPO_DIR, path)
        if os.path.exists(full):
            present.append((path, full, description))
        else:
            print(f"  missing, will skip: {path}")

    if not present:
        raise SystemExit("None of the expected data files are present.")

    print(f"\nFiles to publish under tag {args.tag}:")
    total = 0
    for path, full, description in present:
        total += os.path.getsize(full)
        print(f"  {human(full):>8s}  {os.path.basename(path):38s} {description}")
    print(f"  {'-'*8}")
    print(f"  {total/(1024*1024):.0f} MB total")

    if args.list:
        return

    # gh must be authenticated; fail early with a clear message.
    if subprocess.run(["gh", "auth", "status"], cwd=REPO_DIR,
                      capture_output=True).returncode != 0:
        raise SystemExit(
            "\nGitHub CLI is not authenticated. Run:\n\n    gh auth login\n\n"
            "then re-run this script."
        )

    # Create the release if it is not there yet.
    exists = subprocess.run(["gh", "release", "view", args.tag],
                            cwd=REPO_DIR, capture_output=True).returncode == 0
    if not exists:
        print(f"\nCreating release {args.tag} ...")
        run(["gh", "release", "create", args.tag,
             "--title", args.title, "--notes", DEFAULT_NOTES])
    else:
        print(f"\nRelease {args.tag} already exists; adding any missing assets.")

    already = existing_assets(args.tag)
    for path, full, _ in present:
        name = os.path.basename(path)
        if name in already:
            print(f"  already uploaded, skipping: {name}")
            continue
        print(f"  uploading {name} ({human(full)}) ...")
        run(["gh", "release", "upload", args.tag, full, "--clobber"])

    print(f"\nDone. Release: https://github.com/research-trend-lab/ai-research-topics-and-themes-evolution/releases/tag/{args.tag}")


if __name__ == "__main__":
    main()
