# from fsspec import json
import json

import pandas as pd
import plotly.graph_objects as go
import plotly.express as px



def build_and_save_category_proportion_html(input_path, output_path,
                                            largest_on_top=True):
    """
    Per-year-sorted stacked composition dashboard.

    Each YEAR is sorted independently by that year's own share, so a theme's
    vertical position changes across years (largest share on top by default).
    Keeps search, pagination, per-page count, and a %/count toggle. When the
    visible set changes, the stack is recomputed in the browser so there are no
    gaps and each visible bar re-sorts.

    Input CSV (wide):  category,2015,...,2025  /  Computer Vision,309,...,13556
    """
    # --- wide -> long ---
    df = pd.read_csv(input_path)
    df = df.rename(columns={df.columns[0]: "Theme"})
    df["Theme"] = df["Theme"].astype(str)

    long = df.melt(id_vars="Theme", var_name="Year", value_name="Frequency")
    long["Year"] = pd.to_numeric(long["Year"], errors="coerce")
    long["Frequency"] = pd.to_numeric(long["Frequency"], errors="coerce").fillna(0)
    long = long.dropna(subset=["Year"])
    long["Year"] = long["Year"].astype(int)
    long["Percent"] = long.groupby("Year")["Frequency"].transform(
        lambda x: x / x.sum() * 100 if x.sum() > 0 else 0
    )

    years = sorted(long["Year"].unique())
    year_min, year_max = years[0], years[-1]

    pct = {(r.Year, r.Theme): float(r.Percent) for r in long.itertuples()}
    cnt = {(r.Year, r.Theme): int(r.Frequency) for r in long.itertuples()}

    # legend / rank order by overall total (biggest first)
    totals = long.groupby("Theme")["Frequency"].sum().sort_values(ascending=False)
    legend_order = list(totals.index)
    theme_rank = {t: i + 1 for i, t in enumerate(legend_order)}
    theme_rank_json = json.dumps(theme_rank).replace("</", "<\\/")

    palette = px.colors.qualitative.Dark24 + px.colors.qualitative.Light24
    color_map = {t: palette[i % len(palette)] for i, t in enumerate(legend_order)}

    # initial per-year bases (full view, largest on top)
    base = {}
    for y in years:
        rows = sorted(((pct.get((y, t), 0.0), t) for t in legend_order),
                      key=lambda z: (z[0], z[1]), reverse=not largest_on_top)
        cum = 0.0
        for p, t in rows:
            base[(y, t)] = cum
            cum += p

    fig = go.Figure()
    for t in legend_order:
        heights = [pct.get((y, t), 0.0) for y in years]
        bases = [base[(y, t)] for y in years]
        customdata = [[pct.get((y, t), 0.0), cnt.get((y, t), 0)] for y in years]
        fig.add_bar(
            x=years, y=heights, base=bases, name=t,
            marker_color=color_map[t],
            customdata=customdata,
            text=[f"{h:.1f}%" if h > 0 else "" for h in heights],
            texttemplate="%{text}",
            textposition="inside",
            insidetextanchor="middle",
            cliponaxis=False,
            # NOTE: read share from customdata[0], NOT %{y} (which is the top edge)
            hovertemplate=(
                "<b>%{fullData.name}</b><br>Year: %{x}<br>"
                "Share of year: %{customdata[0]:.2f}%<br>"
                "Count: %{customdata[1]:,}<extra></extra>"
            ),
        )

    fig.update_layout(
        barmode="overlay",            # we position via base ourselves
        bargap=0.15,
        hovermode="closest",
        height=680,
        autosize=True,
        legend_title_text="Theme",
        yaxis_title="% of yearly mentions",
        yaxis=dict(range=[0, 100]),
        title="Theme Composition Over Time (each year sorted by its own share)",
        uniformtext=dict(minsize=8, mode="hide"),
    )
    fig.update_xaxes(dtick=1, tickformat="d")

    graph_html = fig.to_html(
        include_plotlyjs="cdn", full_html=False,
        div_id="theme-trend-plot", config={"responsive": True},
    )

    n_themes = len(legend_order)
    largest_on_top_js = "true" if largest_on_top else "false"

    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Theme Composition Dashboard</title>
    <style>
    * {{ box-sizing: border-box; }}
    body {{ font-family: Arial, sans-serif; margin: 0; padding: 16px; }}
    .page {{ max-width: 1400px; margin: 0 auto; }}
    h1 {{ margin-top: 0; font-size: 1.8rem; }}
    .controls {{ margin: 16px 0 14px; display:flex; gap:10px; align-items:center; flex-wrap:wrap; }}
    input[type=text] {{ padding: 10px 12px; width: 100%; max-width: 420px; border: 1px solid #ccc; border-radius: 6px; font-size: 14px; }}
    input[type=number] {{ padding: 8px; border:1px solid #ccc; border-radius:6px; }}
    .pagination button {{ padding:8px 14px; border:1px solid #aaa; border-radius:6px; background:#f5f5f5; cursor:pointer; }}
    .pagination button:disabled {{ opacity:.4; cursor:default; }}
    #toggleMode {{ padding:8px 14px; border:1px solid #555; border-radius:6px; background:#e8e8e8; cursor:pointer; }}
    .search-results {{ margin: 0 0 16px; font-size: 14px; font-weight: 600; }}
    .plot-container {{ width: 100%; overflow-x: auto; }}
    </style>
    </head>
    <body>
    <div class="page">
        <h1>AI Theme Composition ({year_min}&ndash;{year_max})</h1>
        <div class="controls pagination">
            <button id="prevBtn" disabled>&#8592; Prev</button>
            <span id="pageInfo">Page 1 of 1</span>
            <button id="nextBtn">Next &#8594;</button>
            <label for="itemsPerPage">Per page:</label>
            <input type="number" id="itemsPerPage" value="{n_themes}" min="1" step="1" style="max-width:80px;">
            <button id="toggleMode">Show Count</button>
        </div>
        <div class="controls">
            <input type="text" id="searchBox" placeholder="Search themes...">
        </div>
        <div id="searchResults" class="search-results"></div>
        <div class="plot-container">{graph_html}</div>
    </div>
    <script>
    const THEME_RANK = {theme_rank_json};
    const LARGEST_ON_TOP = {largest_on_top_js};
    let activeQuery = "";
    let currentPage = 1;
    let itemsPerPage = {n_themes};
    let totalPages = 1;
    let showCount = false;
    let visibleIndexSet = new Set();

    function parsePositiveInt(v, fb) {{ const n = Math.floor(Number(v)); return Number.isFinite(n) && n >= 1 ? n : fb; }}
    function escapeRegex(t) {{ const c = "\\.^$*+?()[]{{}}|"; return t.split("").map(ch => (c.includes(ch) ? `\\${{ch}}` : ch)).join(""); }}
    function themeMatches(theme, query) {{
        if (!query) return true;
        const a = theme.toLowerCase(), q = query.toLowerCase();
        if (a.includes(q)) return true;
        const re = new RegExp(`(^|[^a-z0-9])${{escapeRegex(q)}}([^a-z0-9]|$)`);
        return re.test(a);
    }}

    // Recompute per-year stacks for the currently visible traces.
    function relayoutStacks() {{
        const gd = document.getElementById("theme-trend-plot");
        if (!gd || !gd.data || gd.data.length === 0) return;
        const nYears = gd.data[0].x.length;
        const newBase = gd.data.map(() => new Array(nYears).fill(0));
        const newY    = gd.data.map(() => new Array(nYears).fill(0));
        const newText = gd.data.map(() => new Array(nYears).fill(""));

        for (let k = 0; k < nYears; k++) {{
            const items = [];
            visibleIndexSet.forEach(idx => {{
                const cd = gd.data[idx].customdata[k]; // [pct, count]
                items.push({{ idx, val: showCount ? cd[1] : cd[0] }});
            }});
            // ascending -> largest ends on top; flip if largest_on_top=false
            items.sort((a, b) => LARGEST_ON_TOP ? (a.val - b.val) : (b.val - a.val));
            let cum = 0;
            for (const it of items) {{
                newBase[it.idx][k] = cum;
                newY[it.idx][k] = it.val;
                const cd = gd.data[it.idx].customdata[k];
                newText[it.idx][k] = (it.val <= 0) ? "" :
                    (showCount ? Number(cd[1]).toLocaleString() : cd[0].toFixed(1) + "%");
                cum += it.val;
            }}
        }}
        const visible = gd.data.map((_, i) => visibleIndexSet.has(i));
        Plotly.restyle(gd, {{ base: newBase, y: newY, text: newText, visible: visible }});
        if (showCount) {{
            Plotly.relayout(gd, {{ "yaxis.autorange": true, "yaxis.title.text": "Count" }});
        }} else {{
            Plotly.relayout(gd, {{ "yaxis.range": [0, 100], "yaxis.title.text": "% of yearly mentions" }});
        }}
    }}

    function applyFilters() {{
        const gd = document.getElementById("theme-trend-plot");
        const info = document.getElementById("searchResults");
        const pageInfo = document.getElementById("pageInfo");
        const prevBtn = document.getElementById("prevBtn");
        const nextBtn = document.getElementById("nextBtn");
        if (!gd || !gd.data || gd.data.length === 0) return;
        const q = activeQuery.toLowerCase();
        const matching = gd.data
            .map((tr, index) => ({{ index, rank: Number(THEME_RANK[tr.name] || Infinity), m: themeMatches(tr.name, q) }}))
            .filter(it => it.m)
            .sort((a, b) => a.rank - b.rank);

        totalPages = Math.max(1, Math.ceil(matching.length / itemsPerPage));
        if (currentPage > totalPages) currentPage = totalPages;
        const start = (currentPage - 1) * itemsPerPage;
        const pageItems = matching.slice(start, start + itemsPerPage);
        visibleIndexSet = new Set(pageItems.map(it => it.index));

        relayoutStacks();

        if (pageInfo) pageInfo.textContent = `Page ${{currentPage}} of ${{totalPages}}`;
        if (prevBtn) prevBtn.disabled = currentPage <= 1;
        if (nextBtn) nextBtn.disabled = currentPage >= totalPages;
        if (info) info.textContent = `Showing ${{pageItems.length}} of ${{matching.length}} matching themes`;
    }}

    function waitForPlotAndApply(n = 120) {{
        const gd = document.getElementById("theme-trend-plot");
        if (gd && gd.data && gd.data.length > 0) {{ applyFilters(); return; }}
        if (n <= 0) return;
        requestAnimationFrame(() => waitForPlotAndApply(n - 1));
    }}

    document.getElementById("searchBox").addEventListener("input", function() {{ activeQuery = this.value; currentPage = 1; applyFilters(); }});
    document.getElementById("prevBtn").addEventListener("click", function() {{ if (currentPage > 1) {{ currentPage--; applyFilters(); }} }});
    document.getElementById("nextBtn").addEventListener("click", function() {{ if (currentPage < totalPages) {{ currentPage++; applyFilters(); }} }});
    document.getElementById("itemsPerPage").addEventListener("input", function() {{ itemsPerPage = parsePositiveInt(this.value.trim(), {n_themes}); currentPage = 1; applyFilters(); }});
    document.getElementById("toggleMode").addEventListener("click", function() {{ showCount = !showCount; this.textContent = showCount ? "Show %" : "Show Count"; applyFilters(); }});

    waitForPlotAndApply();
    </script>
    </body>
    </html>
    """

    with open(output_path, "w") as f:
        f.write(html)

    print(f"Themes: {n_themes} | Years: {year_min}-{year_max} | largest_on_top={largest_on_top}")
    print(f"Saved dashboard -> {output_path}")

# (CLI)
# def _cli():
#     import argparse
#     p = argparse.ArgumentParser(
#         description="Per-year-sorted theme composition dashboard.")
#     p.add_argument("--input", required=True, help="Wide category-year CSV")
#     p.add_argument("--output", default="sorted_proportion.html")
#     p.add_argument("--largest-at-bottom", action="store_true",
#                    help="Put each year's largest share at the bottom (default: top)")
#     a = p.parse_args()
#     build_and_save_sorted_proportion_html(
#         a.input, a.output, largest_on_top=not a.largest_at_bottom)


# if __name__ == "__main__":
#     _cli()


'''
import json

import pandas as pd
import plotly.express as px


def build_and_save_category_proportion_html(input_path, output_path):
    """
    Build a stacked-bar category-composition dashboard from a wide CSV of the form:

        category,2015,2016,...,2025
        Computer Vision,309,604,...,13556

    Each year's bars sum to 100% (share of that year). A toggle switches the
    y-axis between % share and raw counts.
    """
    # --- data prep: wide (category x year) -> long (Theme, Year, Frequency) ---
    df = pd.read_csv(input_path)
    df = df.rename(columns={df.columns[0]: "Theme"})
    df["Theme"] = df["Theme"].astype(str)

    theme_df = df.melt(id_vars="Theme", var_name="Year", value_name="Frequency")
    theme_df["Year"] = pd.to_numeric(theme_df["Year"], errors="coerce")
    theme_df["Frequency"] = pd.to_numeric(
        theme_df["Frequency"], errors="coerce"
    ).fillna(0)
    theme_df = theme_df.dropna(subset=["Year"])
    theme_df["Year"] = theme_df["Year"].astype(int)

    # --- everything below is unchanged from the original dashboard ---

    # Stacked-bar percentage = share of each YEAR (themes in a year sum to 100%).
    theme_df["Percent"] = theme_df.groupby("Year")["Frequency"] \
        .transform(lambda x: x / x.sum() * 100 if x.sum() > 0 else 0)

    theme_total_count = (
        theme_df.groupby("Theme")["Frequency"]
        .sum()
        .fillna(0)
        .sort_values(ascending=False)
        .to_dict()
    )
    theme_rank = {
        theme: rank
        for rank, theme in enumerate(theme_total_count.keys(), start=1)
    }
    theme_rank_json = json.dumps(theme_rank).replace("</", "<\\/")

    # Stack / legend order follows total size (largest at the bottom of the stack).
    theme_order = list(theme_total_count.keys())

    year_min = int(theme_df["Year"].min())
    year_max = int(theme_df["Year"].max())

    fig = px.bar(
        theme_df,
        x="Year",
        y="Percent",
        color="Theme",
        custom_data=["Frequency", "Percent"],
        category_orders={"Theme": theme_order[::-1]},     # reversed: largest at bottom
        title="General Theme Composition Over Time (% share of each year)"
    )
    # fig.update_layout(
    #     barmode="stack",
    #     bargap=0.15,
    #     hovermode="closest",
    #     height=650,
    #     autosize=True,
    #     legend_title_text="Theme",
    #     yaxis_title="% of yearly mentions",
    #     # Hide labels that would have to shrink below 8px (i.e. on thin segments).
    #     uniformtext=dict(minsize=8, mode="hide")
    # )
    fig.update_layout(
        barmode="stack",
        bargap=0.15,
        hovermode="closest",
        height=650,
        autosize=True,
        legend_title_text="Theme",
        legend=dict(traceorder="reversed"),   # legend stays largest-first, top-down
        yaxis_title="% of yearly mentions",
        uniformtext=dict(minsize=8, mode="hide")
    )
    fig.update_xaxes(dtick=1, tickformat="d")
    fig.update_traces(
        texttemplate="%{y:.1f}%",
        textposition="inside",
        insidetextanchor="middle",
        cliponaxis=False,
        hovertemplate=(
            "<b>%{fullData.name}</b><br>Year: %{x}<br>"
            "Share of year: %{y:.2f}%<br>"
            "Count: %{customdata[0]:,}<extra></extra>"
        )
    )

    graph_html = fig.to_html(
        include_plotlyjs="cdn",
        full_html=False,
        div_id="theme-trend-plot",
        config={"responsive": True}
    )

    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>General Theme Composition Dashboard</title>
    <style>
    * {{
        box-sizing: border-box;
    }}
    body {{
        font-family: Arial, sans-serif;
        margin: 0;
        padding: 16px;
    }}
    .page {{
        max-width: 1400px;
        margin: 0 auto;
    }}
    h1 {{
        margin-top: 0;
        font-size: 1.8rem;
    }}
    .controls {{
        margin: 16px 0 14px;
    }}
    input {{
        padding: 10px 12px;
        width: 100%;
        max-width: 420px;
        border: 1px solid #ccc;
        border-radius: 6px;
        font-size: 14px;
    }}
    .search-results {{
        margin: 0 0 16px;
        display: none;
        font-size: 14px;
        font-weight: 600;
    }}
    .search-results.active {{
        display: block;
    }}
    .no-results {{
        color: #888;
        font-size: 13px;
        font-weight: 400;
    }}
    .plot-container {{
        width: 100%;
        overflow-x: auto;
    }}
    @media (max-width: 768px) {{
        body {{
            padding: 12px;
        }}
        h1 {{
            font-size: 1.4rem;
        }}
        input {{
            max-width: 100%;
        }}
    }}
    </style>
    </head>
    <body>
    <div class="page">
        <h1>AI General Theme Composition ({year_min}&ndash;{year_max})</h1>
        <div class="controls pagination">
            <button id="prevBtn" disabled>&#8592; Prev</button>
            <span id="pageInfo">Page 1 of 1</span>
            <button id="nextBtn">Next &#8594;</button>
            <label for="itemsPerPage">Per page:</label>
            <input type="number" id="itemsPerPage" value="10" min="1" step="1" style="max-width:80px;">
            <button id="toggleMode">Show Count</button>
        </div>
        <div class="controls">
            <input type="text" id="searchBox" placeholder="Search themes...">
        </div>
        <div id="searchResults" class="search-results"></div>
        <div class="plot-container">
            {graph_html}
        </div>
    </div>
    <script>
    const THEME_RANK = {theme_rank_json};
    let activeQuery = "";
    let currentPage = 1;
    let itemsPerPage = 10;
    let totalPages = 1;
    let showCount = false;
    function parsePositiveInt(rawValue, fallback) {{
        const value = Math.floor(Number(rawValue));
        return Number.isFinite(value) && value >= 1 ? value : fallback;
    }}
    function escapeRegex(text) {{
        const regexChars = "\\.^$*+?()[]{{}}|";
        return text
            .split("")
            .map(ch => (regexChars.includes(ch) ? `\\${{ch}}` : ch))
            .join("");
    }}
    function themeMatches(theme, query) {{
        if (!query) return true;
        const normalizedTheme = theme.toLowerCase();
        const normalizedQuery = query.toLowerCase();
        if (normalizedTheme.startsWith(normalizedQuery)) return true;
        if (
            normalizedTheme.endsWith(normalizedQuery)
            && normalizedTheme.length > normalizedQuery.length + 1
        ) {{
            return true;
        }}
        const tokenRegex = new RegExp(
            `(^|[^a-z0-9])${{escapeRegex(normalizedQuery)}}([^a-z0-9]|$)`
        );
        return tokenRegex.test(normalizedTheme);
    }}
    function applyFilters() {{
        const gd = document.getElementById("theme-trend-plot");
        const info = document.getElementById("searchResults");
        const pageInfo = document.getElementById("pageInfo");
        const prevBtn = document.getElementById("prevBtn");
        const nextBtn = document.getElementById("nextBtn");
        if (!gd || !gd.data || gd.data.length === 0) return;
        const query = activeQuery.toLowerCase();
        const matchingItems = gd.data
            .map((trace, index) => ({{
                index,
                rank: Number(THEME_RANK[trace.name] || Infinity),
                searchMatch: themeMatches(trace.name, query)
            }}))
            .filter(item => item.searchMatch)
            .sort((a, b) => a.rank - b.rank);
        totalPages = Math.max(1, Math.ceil(matchingItems.length / itemsPerPage));
        if (currentPage > totalPages) currentPage = totalPages;
        const start = (currentPage - 1) * itemsPerPage;
        const pageItems = matchingItems.slice(start, start + itemsPerPage);
        const selectedIndexes = new Set(pageItems.map(item => item.index));
        const visibilities = gd.data.map((_, index) => selectedIndexes.has(index));
        Plotly.restyle(gd, {{ visible: visibilities }});
        if (pageInfo) pageInfo.textContent = `Page ${{currentPage}} of ${{totalPages}}`;
        if (prevBtn) prevBtn.disabled = currentPage <= 1;
        if (nextBtn) nextBtn.disabled = currentPage >= totalPages;
        if (info) {{
            info.classList.add("active");
            info.innerHTML = `<div>Showing ${{pageItems.length}} of ${{matchingItems.length}} matching themes</div>`;
        }}
    }}
    function applyYMode() {{
        const gd = document.getElementById("theme-trend-plot");
        if (!gd || !gd.data || gd.data.length === 0) return;
        if (showCount) {{
            const newY = gd.data.map(trace => trace.customdata.map(d => d[0]));
            const newTemplates = gd.data.map(() =>
                "<b>%{{fullData.name}}</b><br>Year: %{{x}}<br>Count: %{{y:,}}<extra></extra>"
            );
            Plotly.restyle(gd, {{ y: newY, texttemplate: "%{{y:,}}", hovertemplate: newTemplates }});
            Plotly.relayout(gd, {{ "yaxis.title.text": "Count" }});
        }} else {{
            const newY = gd.data.map(trace => trace.customdata.map(d => d[1]));
            const newTemplates = gd.data.map(() =>
                "<b>%{{fullData.name}}</b><br>Year: %{{x}}<br>Share of year: %{{y:.2f}}%<br>Count: %{{customdata[0]:,}}<extra></extra>"
            );
            Plotly.restyle(gd, {{ y: newY, texttemplate: "%{{y:.1f}}%", hovertemplate: newTemplates }});
            Plotly.relayout(gd, {{ "yaxis.title.text": "% of yearly mentions" }});
        }}
    }}
    function waitForPlotAndApply(attemptsLeft = 120) {{
        const gd = document.getElementById("theme-trend-plot");
        if (gd && gd.data && gd.data.length > 0) {{
            applyFilters();
            return;
        }}
        if (attemptsLeft <= 0) return;
        requestAnimationFrame(() => waitForPlotAndApply(attemptsLeft - 1));
    }}
    document.getElementById("searchBox").addEventListener("input", function() {{
        activeQuery = this.value;
        currentPage = 1;
        applyFilters();
    }});
    document.getElementById("prevBtn").addEventListener("click", function() {{
        if (currentPage > 1) {{ currentPage--; applyFilters(); }}
    }});
    document.getElementById("nextBtn").addEventListener("click", function() {{
        if (currentPage < totalPages) {{ currentPage++; applyFilters(); }}
    }});
    document.getElementById("itemsPerPage").addEventListener("input", function() {{
        itemsPerPage = parsePositiveInt(this.value.trim(), 10);
        currentPage = 1;
        applyFilters();
    }});
    document.getElementById("toggleMode").addEventListener("click", function() {{
        showCount = !showCount;
        this.textContent = showCount ? "Show %" : "Show Count";
        applyYMode();
    }});
    waitForPlotAndApply();
    </script>
    </body>
    </html>
    """

    with open(output_path, "w") as f:
        f.write(html)

    print(f"Themes: {df['Theme'].nunique()} | Years: {year_min}-{year_max}")
    print(f"Saved dashboard → {output_path}")




'''

'''
import json

import pandas as pd
import plotly.express as px


def build_and_save_category_proportion_html(input_path, output_path):
    """
    Build a stacked-bar category-composition dashboard from a wide CSV of the form:

        category,2015,2016,...,2025
        Computer Vision,309,604,...,13556

    Each year's bars sum to 100% (share of that year). A toggle switches the
    y-axis between % share and raw counts.
    """
    # --- data prep: wide (category x year) -> long (Theme, Year, Frequency) ---
    df = pd.read_csv(input_path)
    df = df.rename(columns={df.columns[0]: "Theme"})
    df["Theme"] = df["Theme"].astype(str)

    theme_df = df.melt(id_vars="Theme", var_name="Year", value_name="Frequency")
    theme_df["Year"] = pd.to_numeric(theme_df["Year"], errors="coerce")
    theme_df["Frequency"] = pd.to_numeric(
        theme_df["Frequency"], errors="coerce"
    ).fillna(0)
    theme_df = theme_df.dropna(subset=["Year"])
    theme_df["Year"] = theme_df["Year"].astype(int)

    # --- everything below is unchanged from the original dashboard ---

    # Stacked-bar percentage = share of each YEAR (themes in a year sum to 100%).
    theme_df["Percent"] = theme_df.groupby("Year")["Frequency"] \
        .transform(lambda x: x / x.sum() * 100 if x.sum() > 0 else 0)

    theme_total_count = (
        theme_df.groupby("Theme")["Frequency"]
        .sum()
        .fillna(0)
        .sort_values(ascending=False)
        .to_dict()
    )
    theme_rank = {
        theme: rank
        for rank, theme in enumerate(theme_total_count.keys(), start=1)
    }
    theme_rank_json = json.dumps(theme_rank).replace("</", "<\\/")

    # Stack / legend order follows total size (largest at the bottom of the stack).
    theme_order = list(theme_total_count.keys())

    year_min = int(theme_df["Year"].min())
    year_max = int(theme_df["Year"].max())

    fig = px.bar(
        theme_df,
        x="Year",
        y="Percent",
        color="Theme",
        custom_data=["Frequency", "Percent"],
        category_orders={"Theme": theme_order},
        title="General Theme Composition Over Time (% share of each year)"
    )
    fig.update_layout(
        barmode="stack",
        bargap=0.15,
        hovermode="closest",
        height=650,
        autosize=True,
        legend_title_text="Theme",
        yaxis_title="% of yearly mentions",
        # Hide labels that would have to shrink below 8px (i.e. on thin segments).
        uniformtext=dict(minsize=8, mode="hide")
    )
    fig.update_xaxes(dtick=1, tickformat="d")
    fig.update_traces(
        texttemplate="%{y:.1f}%",
        textposition="inside",
        insidetextanchor="middle",
        cliponaxis=False,
        hovertemplate=(
            "<b>%{fullData.name}</b><br>Year: %{x}<br>"
            "Share of year: %{y:.2f}%<br>"
            "Count: %{customdata[0]:,}<extra></extra>"
        )
    )

    graph_html = fig.to_html(
        include_plotlyjs="cdn",
        full_html=False,
        div_id="theme-trend-plot",
        config={"responsive": True}
    )

    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>General Theme Composition Dashboard</title>
    <style>
    * {{
        box-sizing: border-box;
    }}
    body {{
        font-family: Arial, sans-serif;
        margin: 0;
        padding: 16px;
    }}
    .page {{
        max-width: 1400px;
        margin: 0 auto;
    }}
    h1 {{
        margin-top: 0;
        font-size: 1.8rem;
    }}
    .controls {{
        margin: 16px 0 14px;
    }}
    input {{
        padding: 10px 12px;
        width: 100%;
        max-width: 420px;
        border: 1px solid #ccc;
        border-radius: 6px;
        font-size: 14px;
    }}
    .search-results {{
        margin: 0 0 16px;
        display: none;
        font-size: 14px;
        font-weight: 600;
    }}
    .search-results.active {{
        display: block;
    }}
    .no-results {{
        color: #888;
        font-size: 13px;
        font-weight: 400;
    }}
    .plot-container {{
        width: 100%;
        overflow-x: auto;
    }}
    @media (max-width: 768px) {{
        body {{
            padding: 12px;
        }}
        h1 {{
            font-size: 1.4rem;
        }}
        input {{
            max-width: 100%;
        }}
    }}
    </style>
    </head>
    <body>
    <div class="page">
        <h1>AI General Theme Composition ({year_min}&ndash;{year_max})</h1>
        <div class="controls pagination">
            <button id="prevBtn" disabled>&#8592; Prev</button>
            <span id="pageInfo">Page 1 of 1</span>
            <button id="nextBtn">Next &#8594;</button>
            <label for="itemsPerPage">Per page:</label>
            <input type="number" id="itemsPerPage" value="10" min="1" step="1" style="max-width:80px;">
            <button id="toggleMode">Show Count</button>
        </div>
        <div class="controls">
            <input type="text" id="searchBox" placeholder="Search themes...">
        </div>
        <div id="searchResults" class="search-results"></div>
        <div class="plot-container">
            {graph_html}
        </div>
    </div>
    <script>
    const THEME_RANK = {theme_rank_json};
    let activeQuery = "";
    let currentPage = 1;
    let itemsPerPage = 10;
    let totalPages = 1;
    let showCount = false;
    function parsePositiveInt(rawValue, fallback) {{
        const value = Math.floor(Number(rawValue));
        return Number.isFinite(value) && value >= 1 ? value : fallback;
    }}
    function escapeRegex(text) {{
        const regexChars = "\\.^$*+?()[]{{}}|";
        return text
            .split("")
            .map(ch => (regexChars.includes(ch) ? `\\${{ch}}` : ch))
            .join("");
    }}
    function themeMatches(theme, query) {{
        if (!query) return true;
        const normalizedTheme = theme.toLowerCase();
        const normalizedQuery = query.toLowerCase();
        if (normalizedTheme.startsWith(normalizedQuery)) return true;
        if (
            normalizedTheme.endsWith(normalizedQuery)
            && normalizedTheme.length > normalizedQuery.length + 1
        ) {{
            return true;
        }}
        const tokenRegex = new RegExp(
            `(^|[^a-z0-9])${{escapeRegex(normalizedQuery)}}([^a-z0-9]|$)`
        );
        return tokenRegex.test(normalizedTheme);
    }}
    function applyFilters() {{
        const gd = document.getElementById("theme-trend-plot");
        const info = document.getElementById("searchResults");
        const pageInfo = document.getElementById("pageInfo");
        const prevBtn = document.getElementById("prevBtn");
        const nextBtn = document.getElementById("nextBtn");
        if (!gd || !gd.data || gd.data.length === 0) return;
        const query = activeQuery.toLowerCase();
        const matchingItems = gd.data
            .map((trace, index) => ({{
                index,
                rank: Number(THEME_RANK[trace.name] || Infinity),
                searchMatch: themeMatches(trace.name, query)
            }}))
            .filter(item => item.searchMatch)
            .sort((a, b) => a.rank - b.rank);
        totalPages = Math.max(1, Math.ceil(matchingItems.length / itemsPerPage));
        if (currentPage > totalPages) currentPage = totalPages;
        const start = (currentPage - 1) * itemsPerPage;
        const pageItems = matchingItems.slice(start, start + itemsPerPage);
        const selectedIndexes = new Set(pageItems.map(item => item.index));
        const visibilities = gd.data.map((_, index) => selectedIndexes.has(index));
        Plotly.restyle(gd, {{ visible: visibilities }});
        if (pageInfo) pageInfo.textContent = `Page ${{currentPage}} of ${{totalPages}}`;
        if (prevBtn) prevBtn.disabled = currentPage <= 1;
        if (nextBtn) nextBtn.disabled = currentPage >= totalPages;
        if (info) {{
            info.classList.add("active");
            info.innerHTML = `<div>Showing ${{pageItems.length}} of ${{matchingItems.length}} matching themes</div>`;
        }}
    }}
    function applyYMode() {{
        const gd = document.getElementById("theme-trend-plot");
        if (!gd || !gd.data || gd.data.length === 0) return;
        if (showCount) {{
            const newY = gd.data.map(trace => trace.customdata.map(d => d[0]));
            const newTemplates = gd.data.map(() =>
                "<b>%{{fullData.name}}</b><br>Year: %{{x}}<br>Count: %{{y:,}}<extra></extra>"
            );
            Plotly.restyle(gd, {{ y: newY, texttemplate: "%{{y:,}}", hovertemplate: newTemplates }});
            Plotly.relayout(gd, {{ "yaxis.title.text": "Count" }});
        }} else {{
            const newY = gd.data.map(trace => trace.customdata.map(d => d[1]));
            const newTemplates = gd.data.map(() =>
                "<b>%{{fullData.name}}</b><br>Year: %{{x}}<br>Share of year: %{{y:.2f}}%<br>Count: %{{customdata[0]:,}}<extra></extra>"
            );
            Plotly.restyle(gd, {{ y: newY, texttemplate: "%{{y:.1f}}%", hovertemplate: newTemplates }});
            Plotly.relayout(gd, {{ "yaxis.title.text": "% of yearly mentions" }});
        }}
    }}
    function waitForPlotAndApply(attemptsLeft = 120) {{
        const gd = document.getElementById("theme-trend-plot");
        if (gd && gd.data && gd.data.length > 0) {{
            applyFilters();
            return;
        }}
        if (attemptsLeft <= 0) return;
        requestAnimationFrame(() => waitForPlotAndApply(attemptsLeft - 1));
    }}
    document.getElementById("searchBox").addEventListener("input", function() {{
        activeQuery = this.value;
        currentPage = 1;
        applyFilters();
    }});
    document.getElementById("prevBtn").addEventListener("click", function() {{
        if (currentPage > 1) {{ currentPage--; applyFilters(); }}
    }});
    document.getElementById("nextBtn").addEventListener("click", function() {{
        if (currentPage < totalPages) {{ currentPage++; applyFilters(); }}
    }});
    document.getElementById("itemsPerPage").addEventListener("input", function() {{
        itemsPerPage = parsePositiveInt(this.value.trim(), 10);
        currentPage = 1;
        applyFilters();
    }});
    document.getElementById("toggleMode").addEventListener("click", function() {{
        showCount = !showCount;
        this.textContent = showCount ? "Show %" : "Show Count";
        applyYMode();
    }});
    waitForPlotAndApply();
    </script>
    </body>
    </html>
    """

    with open(output_path, "w") as f:
        f.write(html)

    print(f"Themes: {df['Theme'].nunique()} | Years: {year_min}-{year_max}")
    print(f"Saved dashboard → {output_path}")


'''

'''




'''