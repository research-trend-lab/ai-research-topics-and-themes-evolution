"""Topics over time, computed directly from per-document topic assignments.

No trained BERTopic model required: data_with_topics.csv already stores each
document's topic and date, so the topic x year frequency table (what every
downstream consumer of dtm_topics_over_time.csv actually uses) is a plain
groupby count. Output columns match the original BERTopic-based artifact:

    Topic, Words, Frequency, Timestamp, Normalized_Frequency

Words is the topic's (static) representation from topics.csv; Timestamp is
the year; Normalized_Frequency is the topic's share of that year's documents.
"""

import ast
import os

import pandas as pd


def _static_words(topics_path):
    """Topic -> comma-joined top terms, from topics.csv's Representation."""
    topics = pd.read_csv(topics_path)
    words = {}
    for _, row in topics.iterrows():
        rep = row.get("Representation", "")
        try:
            terms = ast.literal_eval(str(rep))
            if not isinstance(terms, list):
                terms = [str(terms)]
        except (ValueError, SyntaxError):
            terms = [t.strip() for t in str(rep).split(",")]
        words[int(row["Topic"])] = ", ".join(str(t) for t in terms[:5])
    return words


def run_dtm(input_path, topics_path, output_path,
            date_col="Published Date", topic_col="topic"):
    df = pd.read_csv(input_path, usecols=[topic_col, date_col])
    df["year"] = pd.to_datetime(df[date_col], errors="coerce").dt.year
    df = df.dropna(subset=["year", topic_col])
    df["year"] = df["year"].astype(int)

    counts = (
        df.groupby([topic_col, "year"]).size()
        .reset_index(name="Frequency")
        .rename(columns={topic_col: "Topic", "year": "Timestamp"})
    )

    year_totals = df.groupby("year").size()
    counts["Normalized_Frequency"] = counts.apply(
        lambda r: r["Frequency"] / year_totals[r["Timestamp"]], axis=1
    )

    words = _static_words(topics_path)
    counts["Words"] = counts["Topic"].map(words).fillna("")

    counts = counts[["Topic", "Words", "Frequency", "Timestamp", "Normalized_Frequency"]]
    counts = counts.sort_values(["Timestamp", "Topic"]).reset_index(drop=True)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    counts.to_csv(output_path, index=False)
    print(f"Saved topics over time to {output_path} "
          f"({counts['Topic'].nunique()} topics, "
          f"{counts['Timestamp'].min()}-{counts['Timestamp'].max()})")
    return counts
