"""
Build an interactive HTML dashboard of category trends over time.

Input CSV format (first column = category name, rest = year columns):
    category,2015,2016,...,2025
    Computer Vision,309,604,...,13556

Usage:
    python category_trend_dashboard.py \
        --input yearly_counts.csv \
        --output category_trends.html
"""

import argparse
import json

import pandas as pd
import plotly.express as px


def build_and_save_category_trend_html(counts_path, output_path):
    df = pd.read_csv(counts_path)

    # First column is the category label, whatever it is named.
    df = df.rename(columns={df.columns[0]: "Category"})
    df["Category"] = df["Category"].astype(str)

    df_long = df.melt(
        id_vars="Category",
        var_name="Year",
        value_name="Count",
    )

    df_long["Year"] = pd.to_numeric(df_long["Year"], errors="coerce")
    df_long["Count"] = pd.to_numeric(df_long["Count"], errors="coerce").fillna(0)

    df_long = df_long.dropna(subset=["Year"])
    df_long["Year"] = df_long["Year"].astype(int)

    # Share of all papers in that year (each year's counts sum to 100%).
    df_long["Percent"] = df_long.groupby("Year")["Count"].transform(
        lambda x: x / x.sum() * 100 if x.sum() > 0 else 0
    )

    # Rank categories by their peak share, for a stable initial ordering.
    category_max_percent = (
        df_long.groupby("Category")["Percent"]
        .max()
        .fillna(0)
        .sort_values(ascending=False)
        .to_dict()
    )
    category_rank = {
        category: rank
        for rank, category in enumerate(category_max_percent.keys(), start=1)
    }
    category_rank_json = json.dumps(category_rank).replace("</", "<\\/")

    num_categories = df["Category"].nunique()
    year_min = int(df_long["Year"].min())
    year_max = int(df_long["Year"].max())

    fig = px.line(
        df_long,
        x="Year",
        y="Count",  # default view is raw counts (toggle to % in the UI)
        color="Category",
        markers=True,
        custom_data=["Count", "Percent"],
        title="Category Trends Over Time",
    )

    fig.update_layout(
        hovermode="closest",
        height=650,
        autosize=True,
        legend_title_text="Category",
        showlegend=True,
    )

    fig.update_xaxes(dtick=1)  # one tick per year

    fig.update_traces(
        mode="lines+markers",
        hovertemplate=(
            "<b>%{fullData.name}</b><br>"
            "Year: %{x}<br>"
            "Count: %{y:,}<br>"
            "Share: %{customdata[1]:.2f}%<extra></extra>"
        ),
    )

    plot_html = fig.to_html(
        include_plotlyjs=True,
        full_html=False,
        div_id="category-plot",
        config={"responsive": True},
    )

    # Default to showing every category (there are usually only ~20).
    default_per_page = max(num_categories, 1)

    html = f"""
<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Category Trends Dashboard</title>
<style>
    body {{
        font-family: Arial, sans-serif;
        margin: 24px;
    }}

    h1 {{
        margin-bottom: 16px;
    }}

    .controls {{
        display: flex;
        flex-wrap: wrap;
        gap: 12px;
        align-items: center;
        margin-bottom: 8px;
    }}

    input {{
        padding: 6px 8px;
        font-size: 1rem;
    }}

    #filterInfo {{
        margin: 8px 0 16px;
        font-size: 0.95rem;
    }}

    .pagination {{
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        align-items: center;
        margin-bottom: 12px;
    }}

    .pagination button {{
        padding: 6px 14px;
        font-size: 0.95rem;
        cursor: pointer;
        border: 1px solid #aaa;
        border-radius: 4px;
        background: #f5f5f5;
    }}

    .pagination button:disabled {{
        opacity: 0.4;
        cursor: default;
    }}

    #pageInfo {{
        font-size: 0.95rem;
        min-width: 90px;
        text-align: center;
    }}

    #toggleMode {{
        padding: 6px 14px;
        font-size: 0.95rem;
        cursor: pointer;
        border: 1px solid #555;
        border-radius: 4px;
        background: #e8e8e8;
        margin-left: 20px;
    }}
</style>
</head>
<body>

<h1>Category Trends ({year_min}-{year_max})</h1>

<div class="pagination">
    <button id="prevBtn" disabled>&#8592; Prev</button>
    <span id="pageInfo">Page 1 of 1</span>
    <button id="nextBtn">Next &#8594;</button>
    <label for="itemsPerPage" style="margin-left:12px;">Per page:</label>
    <input type="number" id="itemsPerPage" value="{default_per_page}" min="1" step="1" style="width:60px;">
    <button id="toggleMode">Show %</button>
</div>

<div class="controls">
    <input type="text" id="searchBox" placeholder="Search categories...">
</div>

<div id="filterInfo"></div>

{plot_html}

<script>
const CATEGORY_RANK = {category_rank_json};

let activeQuery = "";
let currentPage = 1;
let itemsPerPage = {default_per_page};
let totalPages = 1;
let showCount = true;  // start on counts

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

function categoryMatches(category, query) {{
    if (!query) return true;

    const normalizedCategory = category.toLowerCase();
    const normalizedQuery = query.toLowerCase();

    if (normalizedCategory.includes(normalizedQuery)) return true;

    const tokenRegex = new RegExp(
        `(^|[^a-z0-9])${{escapeRegex(normalizedQuery)}}([^a-z0-9]|$)`
    );
    return tokenRegex.test(normalizedCategory);
}}

function applyFilters() {{
    const gd = document.getElementById("category-plot");
    const info = document.getElementById("filterInfo");
    const pageInfo = document.getElementById("pageInfo");
    const prevBtn = document.getElementById("prevBtn");
    const nextBtn = document.getElementById("nextBtn");

    if (!gd || !gd.data || gd.data.length === 0) return;

    const query = activeQuery.toLowerCase();

    const matchingItems = gd.data
        .map((trace, index) => ({{
            index,
            rank: Number(CATEGORY_RANK[trace.name] || Infinity),
            match: categoryMatches(trace.name, query)
        }}))
        .filter(item => item.match)
        .sort((a, b) => a.rank - b.rank);

    totalPages = Math.max(1, Math.ceil(matchingItems.length / itemsPerPage));
    if (currentPage > totalPages) currentPage = totalPages;

    const start = (currentPage - 1) * itemsPerPage;
    const pageItems = matchingItems.slice(start, start + itemsPerPage);
    const selectedIndexes = new Set(pageItems.map(item => item.index));

    const visibilities = gd.data.map((_, index) => selectedIndexes.has(index));

    if (pageInfo) pageInfo.textContent = `Page ${{currentPage}} of ${{totalPages}}`;
    if (prevBtn) prevBtn.disabled = currentPage <= 1;
    if (nextBtn) nextBtn.disabled = currentPage >= totalPages;

    if (info) {{
        info.textContent =
            `Showing ${{pageItems.length}} of ${{matchingItems.length}} matching categories`;
    }}

    Plotly.restyle(gd, {{ visible: visibilities }});
}}

function applyYMode() {{
    const gd = document.getElementById("category-plot");
    if (!gd || !gd.data || gd.data.length === 0) return;

    if (showCount) {{
        // raw counts stored in customdata[0]
        const newY = gd.data.map(trace => trace.customdata.map(d => d[0]));
        const newTemplates = gd.data.map(() =>
            "<b>%{{fullData.name}}</b><br>Year: %{{x}}<br>Count: %{{y:,}}<br>Share: %{{customdata[1]:.2f}}%<extra></extra>"
        );
        Plotly.restyle(gd, {{ y: newY, hovertemplate: newTemplates }});
        Plotly.relayout(gd, {{ "yaxis.title.text": "Count" }});
    }} else {{
        // percent share stored in customdata[1]
        const newY = gd.data.map(trace => trace.customdata.map(d => d[1]));
        const newTemplates = gd.data.map(() =>
            "<b>%{{fullData.name}}</b><br>Year: %{{x}}<br>Share: %{{y:.2f}}%<br>Count: %{{customdata[0]:,}}<extra></extra>"
        );
        Plotly.restyle(gd, {{ y: newY, hovertemplate: newTemplates }});
        Plotly.relayout(gd, {{ "yaxis.title.text": "% share of year" }});
    }}
}}

function waitForPlotAndApply(attemptsLeft = 120) {{
    const gd = document.getElementById("category-plot");
    if (gd && gd.data && gd.data.length > 0) {{
        applyFilters();
        return;
    }}
    if (attemptsLeft <= 0) return;
    requestAnimationFrame(() => waitForPlotAndApply(attemptsLeft - 1));
}}

document.getElementById("prevBtn").addEventListener("click", function() {{
    if (currentPage > 1) {{ currentPage--; applyFilters(); }}
}});

document.getElementById("nextBtn").addEventListener("click", function() {{
    if (currentPage < totalPages) {{ currentPage++; applyFilters(); }}
}});

document.getElementById("itemsPerPage").addEventListener("input", function() {{
    itemsPerPage = parsePositiveInt(this.value.trim(), {default_per_page});
    currentPage = 1;
    applyFilters();
}});

document.getElementById("searchBox").addEventListener("input", function() {{
    activeQuery = this.value;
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

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"Categories: {num_categories} | Years: {year_min}-{year_max}")
    print(f"Saved dashboard -> {output_path}")


