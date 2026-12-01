import json

import pandas as pd
import plotly.express as px


def build_keyword_trend_html(keyword_path, output_path):
    df = pd.read_csv(keyword_path)
    df = df.iloc[:, 0:25]  # Keep only the first 25 columns (Keyword + 24 years)
    # Rename first column to "Keyword" if needed
    df = df.rename(columns={df.columns[0]: "Keyword"})
    df["Keyword"] = df["Keyword"].astype(str)

    df_long = df.melt(
        id_vars="Keyword",
        var_name="Year",
        value_name="Frequency"
    )

    df_long["Year"] = pd.to_numeric(df_long["Year"], errors="coerce")
    df_long["Frequency"] = pd.to_numeric(
        df_long["Frequency"],
        errors="coerce"
    ).fillna(0)

    df_long = df_long.dropna(subset=["Year"])
    df_long["Year"] = df_long["Year"].astype(int)

    df_long["Percent"] = df_long.groupby("Year")["Frequency"].transform(
        lambda x: x / x.sum() * 100 if x.sum() > 0 else 0
    )

    # Keep only the top-N keywords (by total frequency) so the browser isn't
    # asked to draw hundreds/thousands of line traces (which freezes the page).
    # Percent above is computed over ALL keywords first, so it still reflects
    # each keyword's true share of the year.
    TOP_N = 40
    totals = df_long.groupby("Keyword")["Frequency"].sum()
    top_keywords = totals.sort_values(ascending=False).head(TOP_N).index
    df_long = df_long[df_long["Keyword"].isin(top_keywords)].copy()

    keyword_max_percent = (
        df_long.groupby("Keyword")["Percent"]
        .max()
        .fillna(0)
        .sort_values(ascending=False)
        .to_dict()
    )

    keyword_rank = {
        keyword: rank
        for rank, keyword in enumerate(keyword_max_percent.keys(), start=1)
    }

    keyword_rank_json = json.dumps(keyword_rank).replace("</", "<\\/")

    fig = px.line(
        df_long,
        x="Year",
        y="Percent",
        color="Keyword",
        markers=True,
        custom_data=["Frequency", "Percent"],
        title="Keyword Trends Over Time (%)"
    )

    fig.update_layout(
        hovermode="closest",
        height=650,
        autosize=True,
        legend_title_text="Keyword",
        showlegend=True
    )

    fig.update_traces(
        mode="lines+markers",
        hovertemplate="<b>%{fullData.name}</b><br>Year: %{x}<br>%: %{y:.6f}<br>Count: %{customdata[0]:,}<extra></extra>"
    )

    plot_html = fig.to_html(
        include_plotlyjs=True,
        full_html=False,
        div_id="keyword-plot",
        config={"responsive": True}
    )

    html = f"""
<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Keyword Trends Dashboard</title>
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

<h1>Keyword Trends (2015-2025)</h1>

<div class="pagination">
    <button id="prevBtn" disabled>&#8592; Prev</button>
    <span id="pageInfo">Page 1 of 1</span>
    <button id="nextBtn">Next &#8594;</button>
    <label for="itemsPerPage" style="margin-left:12px;">Per page:</label>
    <input type="number" id="itemsPerPage" value="10" min="1" step="1" style="width:60px;">
    <button id="toggleMode">Show Count</button>
</div>

<div class="controls">
    <input type="text" id="searchBox" placeholder="Search keywords...">
</div>

<div id="filterInfo"></div>

{plot_html}

<script>
const KEYWORD_RANK = {keyword_rank_json};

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

function keywordMatches(keyword, query) {{
    if (!query) return true;

    const normalizedKeyword = keyword.toLowerCase();
    const normalizedQuery = query.toLowerCase();

    if (normalizedKeyword.startsWith(normalizedQuery)) return true;

    if (
        normalizedKeyword.endsWith(normalizedQuery)
        && normalizedKeyword.length > normalizedQuery.length + 1
    ) {{
        return true;
    }}

    const tokenRegex = new RegExp(
        `(^|[^a-z0-9])${{escapeRegex(normalizedQuery)}}([^a-z0-9]|$)`
    );
    return tokenRegex.test(normalizedKeyword);
}}

function applyFilters() {{
    const gd = document.getElementById("keyword-plot");
    const info = document.getElementById("filterInfo");
    const pageInfo = document.getElementById("pageInfo");
    const prevBtn = document.getElementById("prevBtn");
    const nextBtn = document.getElementById("nextBtn");

    if (!gd || !gd.data || gd.data.length === 0) return;

    const query = activeQuery.toLowerCase();

    const matchingItems = gd.data
        .map((trace, index) => ({{
            index,
            rank: Number(KEYWORD_RANK[trace.name] || Infinity),
            match: keywordMatches(trace.name, query)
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
            `Showing ${{pageItems.length}} of ${{matchingItems.length}} matching keywords`;
    }}

    Plotly.restyle(gd, {{ visible: visibilities }});
}}

function applyYMode() {{
    const gd = document.getElementById("keyword-plot");
    if (!gd || !gd.data || gd.data.length === 0) return;

    if (showCount) {{
        // swap y to raw counts stored in customdata[0]
        const newY = gd.data.map(trace => trace.customdata.map(d => d[0]));
        const newTemplates = gd.data.map(() =>
            "<b>%{{fullData.name}}</b><br>Year: %{{x}}<br>Count: %{{y:,}}<extra></extra>"
        );
        Plotly.restyle(gd, {{ y: newY, hovertemplate: newTemplates }});
        Plotly.relayout(gd, {{ "yaxis.title.text": "Count" }});
    }} else {{
        // swap y back to percent stored in customdata[1]
        const newY = gd.data.map(trace => trace.customdata.map(d => d[1]));
        const newTemplates = gd.data.map(() =>
            "<b>%{{fullData.name}}</b><br>Year: %{{x}}<br>%: %{{y:.6f}}<br>Count: %{{customdata[0]:,}}<extra></extra>"
        );
        Plotly.restyle(gd, {{ y: newY, hovertemplate: newTemplates }});
        Plotly.relayout(gd, {{ "yaxis.title.text": "%" }});
    }}
}}

function waitForPlotAndApply(attemptsLeft = 120) {{
    const gd = document.getElementById("keyword-plot");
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
    itemsPerPage = parsePositiveInt(this.value.trim(), 10);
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
