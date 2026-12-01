"""
Theme Lifecycle Modeling + Tested Forecasts (Idea #8)
=====================================================
1. Fits four growth models to every theme's yearly assignment counts:
     - exponential            y_t = a * exp(b t)            (log-linear fit)
     - log-quadratic          log y_t = a + b t + c t^2     (captures accel/decel)
     - logistic (cumulative)  Y_t = L / (1 + exp(-k (t - t0)))
     - Bass diffusion (cum.)  Y_t = M (1 - e^{-(p+q)t}) / (1 + (q/p) e^{-(p+q)t})
2. HONEST BACKTEST: trains on 2015-2022 only, predicts 2023-2025, reports
   MAPE/RMSE per theme per model, and selects the best model per theme by
   backtest MAPE.
3. Refits the winning model on the full 2015-2025 series and projects
   2026-2027, with uncertainty bands derived from the backtest error.
4. Classifies each theme's lifecycle phase from share/growth dynamics:
     emerging | hypergrowth | steady | saturating | revival
   ("revival" = mature theme whose growth re-accelerated after a slowdown,
    e.g. Reinforcement Learning.)

Input
-----
theme_trends.csv with header:  category,2015,2016,...,2025
(one row per theme; the corrected global theme file).

Outputs (written to --outdir, default ./results_lifecycle)
----------------------------------------------------------
model_backtest.csv        MAPE/RMSE of every model on the 2023-2025 holdout
best_models.csv           winning model + 2026/2027 projections with bands
lifecycle_classification.csv  phase + the evidence metrics behind it
forecast_grid.png         small-multiple plot: history, backtest, projection
lifecycle_summary.txt     human-readable summary

Usage
-----
python theme_lifecycle.py --themes theme_trends.csv \
    --train-end 2022 --horizon 2 --outdir results_lifecycle
"""

from scipy.optimize import curve_fit
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import argparse
import os
import warnings

import matplotlib

matplotlib.use("Agg")

warnings.filterwarnings("ignore")
EPS = 1e-9

# ----------------------------------------------------------------------
# Growth models. t is years since series start (0, 1, 2, ...).
# Cumulative models are fit on cumulative counts; annual prediction is the
# first difference of the fitted cumulative curve.
# ----------------------------------------------------------------------


def fit_exponential(t, y):
    b, loga = np.polyfit(t, np.log(np.maximum(y, 1.0)), 1)
    return {"a": float(np.exp(loga)), "b": float(b)}


def pred_exponential(params, t):
    return params["a"] * np.exp(params["b"] * np.asarray(t, dtype=float))


def fit_logquad(t, y):
    c, b, a = np.polyfit(t, np.log(np.maximum(y, 1.0)), 2)
    return {"a": float(a), "b": float(b), "c": float(c)}


def pred_logquad(params, t):
    t = np.asarray(t, dtype=float)
    return np.exp(params["a"] + params["b"] * t + params["c"] * t ** 2)


def _logistic_cum(t, L, k, t0):
    return L / (1.0 + np.exp(-k * (t - t0)))


def fit_logistic(t, y):
    Y = np.cumsum(y)
    p0 = [Y[-1] * 4, 0.5, t[-1]]
    bounds = ([Y[-1], 0.01, 0.0], [Y[-1] * 1000, 3.0, t[-1] + 40])
    popt, _ = curve_fit(_logistic_cum, t, Y, p0=p0, bounds=bounds,
                        maxfev=20000)
    return {"L": float(popt[0]), "k": float(popt[1]), "t0": float(popt[2])}


def pred_logistic(params, t):
    t = np.asarray(t, dtype=float)
    cum = _logistic_cum(t, params["L"], params["k"], params["t0"])
    cum_prev = _logistic_cum(t - 1, params["L"], params["k"], params["t0"])
    return np.maximum(cum - cum_prev, 0.0)


def _bass_cum(t, M, p, q):
    e = np.exp(-(p + q) * (t + 1.0))
    return M * (1.0 - e) / (1.0 + (q / p) * e)


def fit_bass(t, y):
    Y = np.cumsum(y)
    p0 = [Y[-1] * 4, 0.01, 0.5]
    bounds = ([Y[-1], 1e-5, 1e-3], [Y[-1] * 1000, 0.5, 3.0])
    popt, _ = curve_fit(_bass_cum, t, Y, p0=p0, bounds=bounds, maxfev=20000)
    return {"M": float(popt[0]), "p": float(popt[1]), "q": float(popt[2])}


def pred_bass(params, t):
    t = np.asarray(t, dtype=float)
    cum = _bass_cum(t, params["M"], params["p"], params["q"])
    cum_prev = np.where(t >= 1, _bass_cum(t - 1, params["M"], params["p"],
                                          params["q"]), 0.0)
    return np.maximum(cum - cum_prev, 0.0)


MODELS = {
    "exponential": (fit_exponential, pred_exponential),
    "log-quadratic": (fit_logquad, pred_logquad),
    "logistic": (fit_logistic, pred_logistic),
    "bass": (fit_bass, pred_bass),
}


def mape(y_true, y_pred):
    y_true = np.maximum(np.asarray(y_true, dtype=float), EPS)
    return float(np.mean(np.abs(y_pred - y_true) / y_true) * 100)


def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((np.asarray(y_pred) -
                                  np.asarray(y_true)) ** 2)))


# ----------------------------------------------------------------------
# Lifecycle classification
# ----------------------------------------------------------------------

def classify_phase(counts, shares, field_growth, years):
    """Rule-based lifecycle phase from share/growth dynamics.

    Priority: revival > emerging > hypergrowth > saturating > steady.
    Returns (phase, dict of evidence metrics).
    """
    counts = np.asarray(counts, dtype=float)
    shares = np.asarray(shares, dtype=float)
    g = counts[1:] / np.maximum(counts[:-1], EPS) - 1.0       # yoy growth
    fg = np.asarray(field_growth, dtype=float)                # field yoy
    rel = g - fg                                              # excess growth
    n = len(counts)

    g_last = g[-1]
    # mid-life growth trough: min growth over the window ending 2 yrs ago
    mid = slice(max(0, n - 6), n - 2)                          # e.g. 2020-2023
    g_trough = g[mid].min() if g[mid].size else np.nan
    # 3-yr share move
    share_delta3 = shares[-1] - shares[-4]
    early_share = shares[: max(3, n // 3)].mean()
    mature = counts[: n // 2].sum() >= 0.10 * counts.sum() or \
        shares[: n // 2].mean() >= 0.03

    ev = {"growth_last": g_last, "growth_trough_mid": g_trough,
          "excess_growth_last": rel[-1], "share_change_3yr": share_delta3,
          "early_mean_share": early_share, "mature": mature}

    # revival: mature theme, clear slowdown then reacceleration above field
    if mature and np.isfinite(g_trough) and \
            g_last >= g_trough + 0.15 and rel[-1] > 0.02:
        return "revival", ev
    # emerging: small early base, share rising, beating the field recently
    if early_share < 0.02 and share_delta3 > 0 and (rel[-3:] > 0).sum() >= 2:
        return "emerging", ev
    # hypergrowth: beating field growth 3 years running, share rising
    if (rel[-3:] > 0).all() and share_delta3 > 0:
        return "hypergrowth", ev
    # saturating: share falling 3 consecutive years, growth below field
    if (np.diff(shares[-4:]) < 0).all() and rel[-1] < 0:
        return "saturating", ev
    return "steady", ev


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--themes", default="theme_trends.csv")
    ap.add_argument("--train-end", type=int, default=2022)
    ap.add_argument("--horizon", type=int, default=2,
                    help="years to project past the last observed year")
    ap.add_argument("--outdir", default="results_lifecycle")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    df = pd.read_csv(args.themes)
    name_col = df.columns[0]
    year_cols = [c for c in df.columns[1:] if str(c).strip().isdigit()]
    years = np.array([int(c) for c in year_cols])
    counts = df[year_cols].to_numpy(dtype=float)
    themes = df[name_col].astype(str).tolist()

    totals = counts.sum(axis=0)
    shares = counts / np.maximum(totals, EPS)
    field_growth = totals[1:] / totals[:-1] - 1.0

    t_all = years - years[0]
    train_mask = years <= args.train_end
    t_train, t_test = t_all[train_mask], t_all[~train_mask]
    test_years = years[~train_mask]
    future_years = np.arange(years[-1] + 1, years[-1] + 1 + args.horizon)
    t_future = future_years - years[0]

    backtest_rows, best_rows, class_rows = [], [], []
    fits_for_plot = {}

    for i, theme in enumerate(themes):
        y = counts[i]
        y_train, y_test = y[train_mask], y[~train_mask]

        # ---- backtest every model --------------------------------------
        scores = {}
        for mname, (fit, pred) in MODELS.items():
            try:
                params = fit(t_train, y_train)
                y_hat = pred(params, t_test)
                scores[mname] = {"mape": mape(y_test, y_hat),
                                 "rmse": rmse(y_test, y_hat),
                                 "pred": y_hat}
            except Exception as e:                      # fit failure
                scores[mname] = {"mape": np.inf, "rmse": np.inf,
                                 "pred": np.full(len(t_test), np.nan),
                                 "error": str(e)}
            backtest_rows.append({
                "theme": theme, "model": mname,
                "mape_pct": scores[mname]["mape"],
                "rmse": scores[mname]["rmse"],
                **{f"pred_{yr}": scores[mname]["pred"][k]
                   for k, yr in enumerate(test_years)},
                **{f"actual_{yr}": y_test[k]
                   for k, yr in enumerate(test_years)},
            })

        best = min(scores, key=lambda m: scores[m]["mape"])
        best_mape = scores[best]["mape"]

        # ---- refit winner on full history, project forward --------------
        fit, pred = MODELS[best]
        try:
            params_full = fit(t_all, y)
            y_future = pred(params_full, t_future)
            y_fit_hist = pred(params_full, t_all)
        except Exception:
            params_full, y_future = {}, np.full(args.horizon, np.nan)
            y_fit_hist = np.full(len(t_all), np.nan)

        band = best_mape / 100.0
        best_rows.append({
            "theme": theme, "best_model": best,
            "backtest_mape_pct": best_mape,
            **{f"forecast_{yr}": y_future[k]
               for k, yr in enumerate(future_years)},
            **{f"forecast_{yr}_low": y_future[k] * max(0.0, 1 - band)
               for k, yr in enumerate(future_years)},
            **{f"forecast_{yr}_high": y_future[k] * (1 + band)
               for k, yr in enumerate(future_years)},
            "params": str({k: round(v, 4) for k, v in params_full.items()}),
        })
        fits_for_plot[theme] = {
            "backtest_pred": scores[best]["pred"], "future": y_future,
            "hist_fit": y_fit_hist, "model": best, "mape": best_mape,
        }

        # ---- lifecycle phase --------------------------------------------
        phase, ev = classify_phase(y, shares[i], field_growth, years)
        class_rows.append({"theme": theme, "phase": phase,
                           **{k: (round(v, 4) if isinstance(v, float) else v)
                              for k, v in ev.items()}})

    pd.DataFrame(backtest_rows).to_csv(
        os.path.join(args.outdir, "model_backtest.csv"), index=False)
    best_df = pd.DataFrame(best_rows)
    best_df.to_csv(os.path.join(args.outdir, "best_models.csv"), index=False)
    class_df = pd.DataFrame(class_rows)
    class_df.to_csv(os.path.join(args.outdir,
                                 "lifecycle_classification.csv"), index=False)

    # ---- forecast grid plot ----------------------------------------------
    ncols = 4
    nrows = int(np.ceil(len(themes) / ncols))
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(4.4 * ncols, 3.0 * nrows),
                             squeeze=False)
    for i, theme in enumerate(themes):
        ax = axes[i // ncols][i % ncols]
        f = fits_for_plot[theme]
        ax.plot(years, counts[i], "o-", ms=3, label="actual", color="C0")
        ax.plot(test_years, f["backtest_pred"], "s--", ms=4,
                label="backtest pred", color="C3")
        ax.plot(future_years, f["future"], "d--", ms=5,
                label="forecast", color="C2")
        band = f["mape"] / 100.0
        ax.fill_between(future_years,
                        f["future"] * max(0.0, 1 - band),
                        f["future"] * (1 + band),
                        color="C2", alpha=0.2)
        phase = class_df.loc[class_df["theme"] == theme, "phase"].iloc[0]
        ax.set_title(f"{theme}\n[{phase}] best={f['model']} "
                     f"MAPE={f['mape']:.0f}%", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.axvline(args.train_end + 0.5, color="gray", lw=0.8, ls=":")
    for j in range(len(themes), nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")
    axes[0][0].legend(fontsize=7)
    fig.suptitle("Theme lifecycle: backtest (2023-2025 holdout) and "
                 "projection", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(os.path.join(args.outdir, "forecast_grid.png"), dpi=180)
    plt.close(fig)

    # ---- summary -------------------------------------------------------------
    lines = ["THEME LIFECYCLE + FORECAST SUMMARY", "=" * 64, "",
             f"Backtest: train 2015-{args.train_end}, "
             f"holdout {test_years[0]}-{test_years[-1]}", "",
             "Lifecycle phases:"]
    for phase in ["revival", "emerging", "hypergrowth", "saturating",
                  "steady"]:
        members = class_df.loc[class_df["phase"] == phase, "theme"].tolist()
        if members:
            lines.append(f"  {phase.upper():12s} " + ", ".join(members))
    lines += ["", "Per-theme best model, backtest error, and projections:"]
    fy = list(future_years)
    for _, r in best_df.sort_values("backtest_mape_pct").iterrows():
        proj = " / ".join(
            f"{yr}: {r[f'forecast_{yr}']:.0f} "
            f"[{r[f'forecast_{yr}_low']:.0f}-{r[f'forecast_{yr}_high']:.0f}]"
            for yr in fy)
        lines.append(f"  {r['theme'][:38]:40s} {r['best_model']:14s} "
                     f"MAPE {r['backtest_mape_pct']:6.1f}%   {proj}")
    lines += ["", "NOTE: themes with large backtest MAPE (e.g. regime-break "
              "themes like LLMs, where 2015-2022 data cannot anticipate the "
              "2023 explosion) should be reported as such -- the honest "
              "failure is itself a finding about structural breaks."]
    summary = "\n".join(lines)
    with open(os.path.join(args.outdir, "lifecycle_summary.txt"), "w") as f:
        f.write(summary)
    print(summary)


if __name__ == "__main__":
    main()
