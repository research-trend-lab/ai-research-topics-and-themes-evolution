"""
Theme Convergence Analysis (Idea #5)
====================================
Quantifies the "blurring boundaries" finding: which theme PAIRS drive the
rise in themes-per-paper, and how the theme co-occurrence network has
restructured over the decade.

Inputs
------
papers_categorized.csv : per-paper file with columns
    Published Date, Title, Authors, Abstract, URL, Primary Category,
    Category_IDs (e.g. "[3, 12, 15]"), Category_Names
category_map.json      : {"0": "Other / General", "1": "Computer Vision", ...}

Outputs (written to --outdir, default ./results_convergence)
------------------------------------------------------------
themes_per_paper.csv         yearly mean themes/paper (the 2.83 -> 2.99 series)
pair_metrics_by_year.csv     per year, per theme-pair: counts, Jaccard, PMI, NPMI, lift
pair_shift_ranking.csv       pairs ranked by change in association (late vs early window)
pair_mass_contribution.csv   pairs ranked by contribution to co-assignment growth
network_<year>.png           co-occurrence network snapshots (early vs late year)
delta_npmi_heatmap.png       heatmap of NPMI change (late - early)
convergence_summary.txt      human-readable summary of headline findings

Usage
-----
python theme_convergence.py \
    --papers papers_categorized.csv \
    --catmap category_map.json \
    --early 2015 2016 2017 --late 2023 2024 2025 \
    --outdir results_convergence
"""

import argparse
import ast
import itertools
import json
import math
import os
from collections import Counter, defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

# ----------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------

def load_papers(papers_path: str, catmap_path: str,
                drop_other: bool = True) -> pd.DataFrame:
    """Load the categorized papers and parse year + category ID lists."""
    df = pd.read_csv(papers_path)
    with open(catmap_path) as f:
        catmap = {int(k): v for k, v in json.load(f).items()}

    df["year"] = pd.to_datetime(df["Published Date"], errors="coerce").dt.year
    df = df.dropna(subset=["year"])
    df["year"] = df["year"].astype(int)

    def parse_ids(x):
        try:
            ids = ast.literal_eval(str(x))
            ids = [int(i) for i in ids]
        except (ValueError, SyntaxError):
            return []
        if drop_other:
            other_ids = {i for i, name in catmap.items()
                         if name.strip().lower().startswith("other")}
            ids = [i for i in ids if i not in other_ids]
        # de-duplicate while preserving order
        return sorted(set(ids))

    df["cat_ids"] = df["Category_IDs"].apply(parse_ids)
    df = df[df["cat_ids"].map(len) > 0].reset_index(drop=True)
    return df, catmap


# ----------------------------------------------------------------------
# Core statistics
# ----------------------------------------------------------------------

def yearly_counts(df: pd.DataFrame):
    """Per year: number of papers, single-theme counts, pair counts."""
    stats = {}
    for year, g in df.groupby("year"):
        n_papers = len(g)
        singles = Counter()
        pairs = Counter()
        for ids in g["cat_ids"]:
            singles.update(ids)
            pairs.update(itertools.combinations(ids, 2))  # ids sorted -> canonical
        stats[year] = {"n": n_papers, "singles": singles, "pairs": pairs}
    return stats


def pair_metrics(stats: dict, catmap: dict, min_pair_count: int = 5) -> pd.DataFrame:
    """Jaccard, PMI, NPMI, lift for every theme pair, every year."""
    rows = []
    for year, s in sorted(stats.items()):
        n = s["n"]
        for (i, j), nij in s["pairs"].items():
            ni, nj = s["singles"][i], s["singles"][j]
            p_ij = nij / n
            p_i, p_j = ni / n, nj / n
            jacc = nij / (ni + nj - nij)
            lift = p_ij / (p_i * p_j)
            pmi = math.log(lift) if lift > 0 else float("-inf")
            npmi = pmi / (-math.log(p_ij)) if 0 < p_ij < 1 else np.nan
            rows.append({
                "year": year,
                "theme_i": catmap[i], "theme_j": catmap[j],
                "id_i": i, "id_j": j,
                "n_papers": n, "n_i": ni, "n_j": nj, "n_ij": nij,
                "jaccard": jacc, "pmi": pmi, "npmi": npmi, "lift": lift,
                "reliable": nij >= min_pair_count,
            })
    return pd.DataFrame(rows)


def themes_per_paper(df: pd.DataFrame) -> pd.DataFrame:
    tpp = (df.assign(k=df["cat_ids"].map(len))
             .groupby("year")["k"]
             .agg(mean_themes="mean", n_papers="count"))
    tpp["mean_pairs"] = (df.assign(p=df["cat_ids"].map(
        lambda ids: len(ids) * (len(ids) - 1) / 2))
        .groupby("year")["p"].mean())
    return tpp.reset_index()


def window_aggregate(stats: dict, years: list, catmap: dict,
                     min_pair_count: int = 5) -> pd.DataFrame:
    """Pool several years into one window and compute pair metrics on the pool."""
    n = sum(stats[y]["n"] for y in years if y in stats)
    singles, pairs = Counter(), Counter()
    for y in years:
        if y in stats:
            singles.update(stats[y]["singles"])
            pairs.update(stats[y]["pairs"])
    rows = []
    for (i, j), nij in pairs.items():
        ni, nj = singles[i], singles[j]
        p_ij, p_i, p_j = nij / n, ni / n, nj / n
        lift = p_ij / (p_i * p_j)
        pmi = math.log(lift) if lift > 0 else float("-inf")
        npmi = pmi / (-math.log(p_ij)) if 0 < p_ij < 1 else np.nan
        rows.append({"id_i": i, "id_j": j,
                     "theme_i": catmap[i], "theme_j": catmap[j],
                     "n_ij": nij, "n_i": ni, "n_j": nj, "n": n,
                     "jaccard": nij / (ni + nj - nij),
                     "npmi": npmi, "lift": lift,
                     "pair_mass": p_ij,  # expected co-assignments per paper
                     "reliable": nij >= min_pair_count})
    return pd.DataFrame(rows)


def shift_ranking(early_df: pd.DataFrame, late_df: pd.DataFrame) -> pd.DataFrame:
    """Rank pairs by change in association (NPMI) and by change in pair mass."""
    key = ["id_i", "id_j", "theme_i", "theme_j"]
    m = early_df.merge(late_df, on=key, how="outer",
                       suffixes=("_early", "_late"))
    m["npmi_early"] = m["npmi_early"].fillna(0.0)
    m["npmi_late"] = m["npmi_late"].fillna(0.0)
    m["pair_mass_early"] = m["pair_mass_early"].fillna(0.0)
    m["pair_mass_late"] = m["pair_mass_late"].fillna(0.0)
    m["delta_npmi"] = m["npmi_late"] - m["npmi_early"]
    m["delta_pair_mass"] = m["pair_mass_late"] - m["pair_mass_early"]
    # only rank pairs that are reliable in at least the late window
    m = m[m["reliable_late"].fillna(False) & m["reliable_early"].fillna(False)]
    return m.sort_values("delta_npmi", ascending=False)


def pair_mass_table(early_df: pd.DataFrame, late_df: pd.DataFrame) -> pd.DataFrame:
    """Every pair's contribution to the growth in co-assignments.

    Unlike shift_ranking, no pair is dropped for being rare in one window:
    a pair that barely existed early and is common late is exactly the
    growth this table is meant to show. NPMI is left blank where a pair
    does not occur in that window.
    """
    key = ["id_i", "id_j", "theme_i", "theme_j"]
    m = early_df.merge(late_df, on=key, how="outer",
                       suffixes=("_early", "_late"))
    for col in ["n_ij_early", "n_ij_late", "pair_mass_early", "pair_mass_late"]:
        m[col] = m[col].fillna(0)
    m["n_ij_early"] = m["n_ij_early"].astype(int)
    m["n_ij_late"] = m["n_ij_late"].astype(int)
    m["delta_pair_mass"] = m["pair_mass_late"] - m["pair_mass_early"]
    m["share_of_growth_pct"] = 100 * m["delta_pair_mass"] / m["delta_pair_mass"].sum()
    return m.sort_values("delta_pair_mass", ascending=False)


# ----------------------------------------------------------------------
# Visualisation
# ----------------------------------------------------------------------

def draw_network(window_df: pd.DataFrame, singles: Counter, catmap: dict,
                 title: str, path: str, npmi_threshold: float = 0.05,
                 top_edges: int = 40):
    """Draw a theme co-occurrence network for one window/year."""
    g = nx.Graph()
    for cid, cnt in singles.items():
        g.add_node(catmap[cid], volume=cnt)

    edges = window_df[(window_df["reliable"]) &
                      (window_df["npmi"] > npmi_threshold)]
    edges = edges.nlargest(top_edges, "npmi")
    for _, r in edges.iterrows():
        g.add_edge(r["theme_i"], r["theme_j"], weight=r["npmi"])

    g.remove_nodes_from(list(nx.isolates(g)))
    if g.number_of_edges() == 0:
        print(f"[warn] no edges above threshold for {title}; skipping figure")
        return

    communities = nx.algorithms.community.greedy_modularity_communities(
        g, weight="weight")
    color_of = {}
    for ci, comm in enumerate(communities):
        for node in comm:
            color_of[node] = ci

    pos = nx.spring_layout(g, weight="weight", seed=42, k=1.4)
    sizes = [220 + 18 * math.sqrt(g.nodes[n].get("volume", 1)) for n in g]
    colors = [color_of[n] for n in g]
    widths = [1 + 10 * g[u][v]["weight"] for u, v in g.edges()]

    plt.figure(figsize=(11, 8.5))
    nx.draw_networkx_edges(g, pos, width=widths, alpha=0.35)
    nx.draw_networkx_nodes(g, pos, node_size=sizes, node_color=colors,
                           cmap=plt.cm.Set2, alpha=0.9)
    nx.draw_networkx_labels(g, pos, font_size=9)
    plt.title(title)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()
    print(f"[ok] wrote {path}  ({g.number_of_nodes()} nodes, "
          f"{g.number_of_edges()} edges, {len(communities)} communities)")


def draw_delta_heatmap(shift: pd.DataFrame, catmap: dict, path: str):
    themes = sorted({t for t in catmap.values()
                     if not t.strip().lower().startswith("other")})
    idx = {t: k for k, t in enumerate(themes)}
    mat = np.zeros((len(themes), len(themes)))
    for _, r in shift.iterrows():
        a, b = idx.get(r["theme_i"]), idx.get(r["theme_j"])
        if a is None or b is None:
            continue
        mat[a, b] = mat[b, a] = r["delta_npmi"]
    lim = np.abs(mat).max() or 1.0
    plt.figure(figsize=(11, 9))
    plt.imshow(mat, cmap="RdBu_r", vmin=-lim, vmax=lim)
    plt.colorbar(label="Delta NPMI (late - early)")
    plt.xticks(range(len(themes)), themes, rotation=90, fontsize=8)
    plt.yticks(range(len(themes)), themes, fontsize=8)
    plt.title("Change in theme association, late vs early window")
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()
    print(f"[ok] wrote {path}")


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--papers", default="papers_categorized.csv")
    ap.add_argument("--catmap", default="category_map.json")
    ap.add_argument("--early", nargs="+", type=int,
                    default=[2015, 2016, 2017])
    ap.add_argument("--late", nargs="+", type=int,
                    default=[2023, 2024, 2025])
    ap.add_argument("--min-pair-count", type=int, default=5)
    ap.add_argument("--keep-other", action="store_true",
                    help="keep the Other/General category")
    ap.add_argument("--outdir", default="results_convergence")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    df, catmap = load_papers(args.papers, args.catmap,
                             drop_other=not args.keep_other)
    print(f"[ok] loaded {len(df)} papers, years "
          f"{df['year'].min()}-{df['year'].max()}")

    # 1. themes-per-paper series -------------------------------------------
    tpp = themes_per_paper(df)
    tpp.to_csv(os.path.join(args.outdir, "themes_per_paper.csv"), index=False)

    # 2. yearly pair metrics ------------------------------------------------
    stats = yearly_counts(df)
    pm = pair_metrics(stats, catmap, args.min_pair_count)
    pm.to_csv(os.path.join(args.outdir, "pair_metrics_by_year.csv"),
              index=False)

    # 3. early vs late windows ---------------------------------------------
    early = window_aggregate(stats, args.early, catmap, args.min_pair_count)
    late = window_aggregate(stats, args.late, catmap, args.min_pair_count)
    shift = shift_ranking(early, late)
    shift.to_csv(os.path.join(args.outdir, "pair_shift_ranking.csv"),
                 index=False)

    # 4. contribution to co-assignment growth ------------------------------
    mass = pair_mass_table(early, late)
    mass_cols = ["theme_i", "theme_j", "n_ij_early", "n_ij_late",
                 "pair_mass_early", "pair_mass_late", "delta_pair_mass",
                 "share_of_growth_pct", "npmi_early", "npmi_late"]
    mass[mass_cols].to_csv(
        os.path.join(args.outdir, "pair_mass_contribution.csv"), index=False)

    # 5. network snapshots --------------------------------------------------
    for years, label in [(args.early, "early"), (args.late, "late")]:
        win = window_aggregate(stats, years, catmap, args.min_pair_count)
        singles = Counter()
        for y in years:
            if y in stats:
                singles.update(stats[y]["singles"])
        yr_label = f"{min(years)}-{max(years)}"
        draw_network(win, singles, catmap,
                     title=f"Theme co-occurrence network, {yr_label}",
                     path=os.path.join(args.outdir,
                                       f"network_{label}_{yr_label}.png"))

    # 6. heatmap -------------------------------------------------------------
    draw_delta_heatmap(shift, catmap,
                       os.path.join(args.outdir, "delta_npmi_heatmap.png"))

    # 7. summary --------------------------------------------------------------
    lines = ["THEME CONVERGENCE SUMMARY", "=" * 60, "",
             "Mean themes per paper by year:"]
    for _, r in tpp.iterrows():
        lines.append(f"  {int(r['year'])}: {r['mean_themes']:.3f} "
                     f"(pairs/paper {r['mean_pairs']:.3f}, "
                     f"n={int(r['n_papers'])})")
    lines += ["", "Top 15 pairs by RISING association (delta NPMI):"]
    for _, r in shift.head(15).iterrows():
        lines.append(f"  {r['theme_i']}  x  {r['theme_j']}: "
                     f"NPMI {r['npmi_early']:.3f} -> {r['npmi_late']:.3f} "
                     f"(delta {r['delta_npmi']:+.3f})")
    lines += ["", "Top 15 pairs by FALLING association:"]
    for _, r in shift.tail(15).iloc[::-1].iterrows():
        lines.append(f"  {r['theme_i']}  x  {r['theme_j']}: "
                     f"NPMI {r['npmi_early']:.3f} -> {r['npmi_late']:.3f} "
                     f"(delta {r['delta_npmi']:+.3f})")
    lines += ["", "Top 15 pairs by contribution to co-assignment growth "
              "(delta expected co-assignments per paper):"]
    for _, r in mass.head(15).iterrows():
        lines.append(f"  {r['theme_i']}  x  {r['theme_j']}: "
                     f"{r['pair_mass_early']:.4f} -> {r['pair_mass_late']:.4f}"
                     f" (delta {r['delta_pair_mass']:+.4f})")
    summary = "\n".join(lines)
    with open(os.path.join(args.outdir, "convergence_summary.txt"), "w") as f:
        f.write(summary)
    print("\n" + summary)


if __name__ == "__main__":
    main()