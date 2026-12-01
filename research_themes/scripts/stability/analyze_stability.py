"""Classifier stability, step 2: pairwise adjusted Rand index between repeats.

Reads outputs/stability/classifier_repeats/labels_<model>_repN.csv (written
by classifier_repeats.py) and, for each model, prints the mean and range of
the adjusted Rand index over every pair of repeats. ARI compares how two
runs group the same papers: 1 means identical groupings, 0 means agreement
no better than chance.

Usage (from the repo root):
    python -m research_themes.scripts.stability.analyze_stability
"""

import os
import re

import pandas as pd
from sklearn.metrics import adjusted_rand_score

REPO_DIR = os.getcwd()
REPEATS_DIR = os.path.join(REPO_DIR, "outputs", "stability", "classifier_repeats")


def main():
    if not os.path.isdir(REPEATS_DIR):
        print("No repeat files found. Run `themes stability-repeats` first.")
        return

    files_by_model = {}
    for filename in sorted(os.listdir(REPEATS_DIR)):
        match = re.match(r"labels_(.+)_rep(\d+)\.csv", filename)
        if match is not None:
            files_by_model.setdefault(match.group(1), []).append(filename)

    if not files_by_model:
        print("No repeat files found. Run `themes stability-repeats` first.")
        return

    for model, filenames in sorted(files_by_model.items()):
        if len(filenames) < 2:
            print(f"{model}: only {len(filenames)} repeat, need at least 2")
            continue

        labels = [
            pd.read_csv(os.path.join(REPEATS_DIR, name))["category_id"].tolist()
            for name in filenames
        ]
        values = [
            adjusted_rand_score(labels[i], labels[j])
            for i in range(len(labels))
            for j in range(i + 1, len(labels))
        ]
        mean = sum(values) / len(values)
        print(f"{model}: {len(filenames)} repeats, {len(values)} pairs, "
              f"mean ARI {mean:.3f}, range [{min(values):.3f}, {max(values):.3f}]")


if __name__ == "__main__":
    main()
