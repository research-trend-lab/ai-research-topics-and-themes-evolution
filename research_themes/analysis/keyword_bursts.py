"""
Keyword Burst Detection (Idea #7)
=================================
Scans the FULL LLM-extracted keyword vocabulary for burst behaviour and for
"early-stage LLM analogs": keywords whose current trajectory resembles the
pre-explosion trajectory of "large language models" in 2019-2021.

Three complementary detectors are run on every keyword:

1. Kleinberg two-state burst detection (batched variant, Viterbi decoding)
   -> finds intervals where a keyword's SHARE of yearly mentions is
      significantly above its own baseline rate.
2. Share z-score surge -> keywords whose 2025 share is many standard
   deviations above their 2015-2023 mean share.
3. Ignition score -> small-base keywords accelerating over the last three
   years (the shape LLM had in 2020-2022, before its 2023 explosion).

IMPORTANT: run this on the FULL keyword x year matrix (every keyword the
Llama extractor produced, not the top-10 file). The expected format is
identical to keyword_trends.csv, just with all rows:

    Keyword,2015,2016,...,2025
    large language models,0,0,...,8456
    ...

Because keyword totals grow ~150x over the period, all detectors operate on
SHARES (keyword mentions / total mentions that year), so a keyword only
bursts if it grows faster than the field itself.

Outputs (written to --outdir, default ./results_bursts)
-------------------------------------------------------
bursts_kleinberg.csv       every detected burst interval with weight
surge_zscores.csv          all keywords ranked by 2025 share z-score
ignition_ranking.csv       emerging small-base keywords ranked by ignition score
emerging_trajectories.png  small-multiple plot of the top emerging keywords
bursts_summary.txt         human-readable summary

Usage
-----
python3 keyword_bursts.py --keywords keyword_trends_full.csv \
    --outdir results_bursts --s 2.0 --gamma 1.0
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import argparse
import os

import matplotlib

matplotlib.use("Agg")

EPS = 1e-12

# ----------------------------------------------------------------------
# Kleinberg two-state burst detection (batched documents variant)
# ----------------------------------------------------------------------


def kleinberg_bursts(r, d, s=2.0, gamma=1.0):
    """Two-state Kleinberg burst detection for batched count data.

    Parameters
    ----------
    r : array of keyword mentions per year
    d : array of TOTAL mentions per year (all keywords)
    s : burst state rate multiplier (p1 = s * p0)
    gamma : transition cost parameter (higher = harder to enter burst state)

    Returns
    -------
    states : 0/1 array (1 = burst) from Viterbi decoding
    weight_per_t : per-year burst weight (cost saving of burst state)
    """
    r = np.asarray(r, dtype=float)
    d = np.asarray(d, dtype=float)
    n = len(r)
    p0 = max(r.sum() / max(d.sum(), EPS), EPS)          # baseline rate
    p1 = min(s * p0, 1 - EPS)                            # burst rate
    if p1 <= p0:                                         # degenerate
        return np.zeros(n, dtype=int), np.zeros(n)

    def cost(p, rt, dt):
        # negative binomial log-likelihood (combinatorial term cancels)
        return -(rt * np.log(p) + (dt - rt) * np.log(1 - p))

    trans = gamma * np.log(max(n, 2))                    # cost of 0 -> 1

    # Viterbi over 2 states
    C = np.full((n, 2), np.inf)
    B = np.zeros((n, 2), dtype=int)
    C[0, 0] = cost(p0, r[0], d[0])
    C[0, 1] = cost(p1, r[0], d[0]) + trans
    for t in range(1, n):
        for q in (0, 1):
            stay = C[t - 1, q]
            move = C[t - 1, 1 - q] + (trans if q == 1 else 0.0)
            if stay <= move:
                C[t, q], B[t, q] = stay, q
            else:
                C[t, q], B[t, q] = move, 1 - q
            C[t, q] += cost(p0 if q == 0 else p1, r[t], d[t])

    states = np.zeros(n, dtype=int)
    states[-1] = int(C[-1, 1] < C[-1, 0])
    for t in range(n - 1, 0, -1):
        states[t - 1] = B[t, states[t]]

    weight = np.where(states == 1,
                      cost(p0, r, d) - cost(p1, r, d), 0.0)
    return states, weight


def bursts_to_intervals(states, weight, years):
    intervals = []
    t = 0
    n = len(states)
    while t < n:
        if states[t] == 1:
            start = t
            while t < n and states[t] == 1:
                t += 1
            intervals.append({
                "start": years[start], "end": years[t - 1],
                "weight": float(weight[start:t].sum()),
            })
        else:
            t += 1
    return intervals


# ----------------------------------------------------------------------
# Detector 2: share z-score surge
# ----------------------------------------------------------------------

def surge_zscore(share, base_idx, probe_idx):
    base = share[base_idx]
    mu, sd = base.mean(), base.std(ddof=1)
    if sd < EPS:
        sd = max(mu, EPS)  # avoid infinite z for all-zero baselines
    return (share[probe_idx] - mu) / sd


# ----------------------------------------------------------------------
# Detector 3: ignition score (early-stage LLM analogs)
# ----------------------------------------------------------------------

def ignition_score(share, counts, years,
                   max_base_share_ratio=0.25, min_recent_count=30):
    """Score keywords that look like LLM circa 2020-2022: small historical
    base, accelerating multi-year growth in SHARE terms.

    score = geometric mean of the last two share growth ratios, provided the
    keyword (a) has enough recent volume to be real, (b) had a small share
    before the recent window, and (c) is accelerating (g_last >= g_prev).
    Returns (score, g_prev, g_last) or (0, ., .) if not emerging.
    """
    y = list(years)
    i25, i24, i23 = y.index(y[-1]), y.index(y[-2]), y.index(y[-3])
    if counts[i25] < min_recent_count:
        return 0.0, np.nan, np.nan
    hist_peak = max(share[: i23 + 1].max(), EPS)
    if hist_peak > max_base_share_ratio * max(share[i25], EPS):
        return 0.0, np.nan, np.nan          # not small-base: already mature
    g_prev = share[i24] / max(share[i23], EPS)
    g_last = share[i25] / max(share[i24], EPS)
    if g_last < 1.0:                        # must still be growing
        return 0.0, g_prev, g_last
    score = float(np.sqrt(max(g_prev, EPS) * max(g_last, EPS)))
    if g_last >= g_prev:                    # acceleration bonus
        score *= 1.5
    return score, g_prev, g_last


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keywords", default="keyword_trends_full.csv",
                    help="FULL keyword x year matrix (all keywords)")
    ap.add_argument("--s", type=float, default=2.0,
                    help="Kleinberg burst intensity multiplier")
    ap.add_argument("--gamma", type=float, default=1.0,
                    help="Kleinberg transition cost")
    ap.add_argument("--min-total", type=int, default=20,
                    help="ignore keywords with fewer total mentions")
    ap.add_argument("--top-plot", type=int, default=12)
    ap.add_argument("--outdir", default="results_bursts")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    df = pd.read_csv(args.keywords)
    kw_col = df.columns[0]
    year_cols = [c for c in df.columns[1:] if str(c).strip().isdigit()]
    years = [int(c) for c in year_cols]
    counts = df[year_cols].to_numpy(dtype=float)
    keywords = df[kw_col].astype(str).to_numpy()

    totals = counts.sum(axis=0)             # yearly totals over full vocab
    shares = counts / np.maximum(totals, EPS)

    keep = counts.sum(axis=1) >= args.min_total
    print(f"[ok] {keep.sum()} / {len(keywords)} keywords pass "
          f"min-total >= {args.min_total}")

    # ---- 1. Kleinberg ----------------------------------------------------
    burst_rows = []
    for idx in np.where(keep)[0]:
        states, weight = kleinberg_bursts(counts[idx], totals,
                                          s=args.s, gamma=args.gamma)
        for iv in bursts_to_intervals(states, weight, years):
            burst_rows.append({"keyword": keywords[idx], **iv,
                               "total_mentions": int(counts[idx].sum()),
                               "mentions_2025": int(counts[idx, -1])})
    bursts = (pd.DataFrame(burst_rows)
              .sort_values("weight", ascending=False)
              if burst_rows else pd.DataFrame(
                  columns=["keyword", "start", "end", "weight"]))
    bursts.to_csv(os.path.join(args.outdir, "bursts_kleinberg.csv"),
                  index=False)

    # currently-bursting = burst interval reaching the final year
    current = bursts[bursts["end"] == years[-1]] if len(bursts) else bursts

    # ---- 2. z-score surge -------------------------------------------------
    base_idx = np.arange(0, len(years) - 2)       # 2015..2023
    probe_idx = len(years) - 1                    # 2025
    zrows = []
    for idx in np.where(keep)[0]:
        z = surge_zscore(shares[idx], base_idx, probe_idx)
        zrows.append({"keyword": keywords[idx], "z_2025": z,
                      "share_2025": shares[idx, -1],
                      "mentions_2025": int(counts[idx, -1]),
                      "total_mentions": int(counts[idx].sum())})
    zdf = pd.DataFrame(zrows).sort_values("z_2025", ascending=False)
    zdf.to_csv(os.path.join(args.outdir, "surge_zscores.csv"), index=False)

    # ---- 3. ignition (LLM-analog) ranking ----------------------------------
    irows = []
    for idx in np.where(keep)[0]:
        score, g_prev, g_last = ignition_score(shares[idx], counts[idx],
                                               years)
        if score > 0:
            irows.append({"keyword": keywords[idx],
                          "ignition_score": score,
                          "share_growth_prev": g_prev,
                          "share_growth_last": g_last,
                          "mentions_2023": int(counts[idx, -3]),
                          "mentions_2024": int(counts[idx, -2]),
                          "mentions_2025": int(counts[idx, -1])})
    idf = (pd.DataFrame(irows)
           .sort_values("ignition_score", ascending=False)
           if irows else pd.DataFrame(columns=["keyword", "ignition_score"]))
    idf.to_csv(os.path.join(args.outdir, "ignition_ranking.csv"), index=False)

    # ---- plot top emerging trajectories ------------------------------------
    plot_kws = list(idf.head(args.top_plot)["keyword"]) if len(idf) else \
        list(zdf.head(args.top_plot)["keyword"])
    if plot_kws:
        ncols = 3
        nrows = int(np.ceil(len(plot_kws) / ncols))
        fig, axes = plt.subplots(nrows, ncols,
                                 figsize=(4.2 * ncols, 2.9 * nrows),
                                 squeeze=False)
        kw_index = {k: i for i, k in enumerate(keywords)}
        for ax_i, kw in enumerate(plot_kws):
            ax = axes[ax_i // ncols][ax_i % ncols]
            row = counts[kw_index[kw]]
            ax.plot(years, row, marker="o", ms=3)
            ax.set_title(kw, fontsize=9)
            ax.set_yscale("symlog")
            ax.tick_params(labelsize=7)
        for ax_i in range(len(plot_kws), nrows * ncols):
            axes[ax_i // ncols][ax_i % ncols].axis("off")
        fig.suptitle("Top emerging keywords (mentions per year, symlog)",
                     fontsize=12)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        path = os.path.join(args.outdir, "emerging_trajectories.png")
        fig.savefig(path, dpi=200)
        plt.close(fig)
        print(f"[ok] wrote {path}")

    # ---- summary -------------------------------------------------------------
    lines = ["KEYWORD BURST SUMMARY", "=" * 60, "",
             f"Vocabulary analysed: {int(keep.sum())} keywords, "
             f"{years[0]}-{years[-1]}", "",
             "Strongest Kleinberg bursts (all time):"]
    for _, r in bursts.head(15).iterrows():
        lines.append(f"  {r['keyword']}: burst {int(r['start'])}-"
                     f"{int(r['end'])}, weight {r['weight']:.1f}")
    lines += ["", f"Bursting NOW (interval reaches {years[-1]}):"]
    for _, r in current.head(15).iterrows():
        lines.append(f"  {r['keyword']}: since {int(r['start'])}, "
                     f"weight {r['weight']:.1f}, "
                     f"{int(r['mentions_2025'])} mentions in {years[-1]}")
    lines += ["", "Top ignition candidates (small base, accelerating - "
              "'the next LLM-shaped curves'):"]
    for _, r in idf.head(15).iterrows():
        lines.append(f"  {r['keyword']}: score {r['ignition_score']:.2f}, "
                     f"{int(r['mentions_2023'])} -> "
                     f"{int(r['mentions_2024'])} -> "
                     f"{int(r['mentions_2025'])} mentions")
    summary = "\n".join(lines)
    with open(os.path.join(args.outdir, "bursts_summary.txt"), "w") as f:
        f.write(summary)
    print("\n" + summary)


if __name__ == "__main__":
    main()
