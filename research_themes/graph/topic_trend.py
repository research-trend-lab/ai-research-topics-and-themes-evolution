import json

import pandas as pd
import plotly.express as px


def build_and_save_topic_trend_html(dtm_path, refined_path, output_path):
    dtm = pd.read_csv(dtm_path)
    refined = pd.read_csv(refined_path)

    dtm = dtm[dtm["Topic"] != -1]
    dtm["Year"] = dtm["Timestamp"].astype(int)

    dtm = dtm.merge(
        refined[['Topic', 'Topic summary']],
        on='Topic',
        how='left'
    )

    df = (
        dtm.groupby(['Topic summary', 'Year'])['Frequency']
        .sum()
        .reset_index()
    )

    df['Percent'] = df.groupby('Topic summary')['Frequency'] \
        .transform(lambda x: x / x.sum() * 100 if x.sum() > 0 else 0)

    topic_total_count = (
        df.groupby("Topic summary")["Frequency"]
        .sum()
        .fillna(0)
        .sort_values(ascending=False)
        .to_dict()
    )

    topic_rank = {
        topic: rank
        for rank, topic in enumerate(topic_total_count.keys(), start=1)
    }

    topic_rank_json = json.dumps(topic_rank).replace("</", "<\\/")

    fig_all = px.line(
        df,
        x="Year",
        y="Percent",
        color="Topic summary",
        markers=True,
        custom_data=["Frequency", "Percent"],
        title="All Topics Over Time (% of topic's total mentions)"
    )

    fig_all.update_layout(
        hovermode="closest",
        height=650,
        autosize=True,
        legend_title_text="Topic",
        showlegend=True,
        yaxis_title="% of topic's mentions"
    )

    fig_all.update_traces(
        mode="lines+markers",
        hovertemplate="<b>%{fullData.name}</b><br>Year: %{x}<br>% of topic total: %{y:.4f}<br>Count: %{customdata[0]:,}<extra></extra>"
    )

    all_html = fig_all.to_html(
        include_plotlyjs='cdn',
        full_html=False,
        div_id="all-topics-plot",
        config={"responsive": True}
    )

    html = f"""
<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Topic Trends Dashboard</title>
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

<h1>AI Topic Trends (2015–2025)</h1>

<div class="pagination">
    <button id="prevBtn" disabled>&#8592; Prev</button>
    <span id="pageInfo">Page 1 of 1</span>
    <button id="nextBtn">Next &#8594;</button>
    <label for="itemsPerPage" style="margin-left:12px;">Per page:</label>
    <input type="number" id="itemsPerPage" value="10" min="1" step="1" style="width:60px;">
    <button id="toggleMode">Show Count</button>
</div>

<div class="controls">
    <input type="text" id="searchBox" placeholder="Search topics...">
</div>

<div id="filterInfo"></div>

{all_html}

<script>
const TOPIC_RANK = {topic_rank_json};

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

function topicMatches(topic, query) {{
    if (!query) return true;

    const normalizedTopic = topic.toLowerCase();
    const normalizedQuery = query.toLowerCase();

    if (normalizedTopic.startsWith(normalizedQuery)) return true;

    if (
        normalizedTopic.endsWith(normalizedQuery)
        && normalizedTopic.length > normalizedQuery.length + 1
    ) {{
        return true;
    }}

    const tokenRegex = new RegExp(
        `(^|[^a-z0-9])${{escapeRegex(normalizedQuery)}}([^a-z0-9]|$)`
    );
    return tokenRegex.test(normalizedTopic);
}}

function applyFilters() {{
    const gd = document.getElementById("all-topics-plot");
    const info = document.getElementById("filterInfo");
    const pageInfo = document.getElementById("pageInfo");
    const prevBtn = document.getElementById("prevBtn");
    const nextBtn = document.getElementById("nextBtn");

    if (!gd || !gd.data || gd.data.length === 0) return;

    const query = activeQuery.toLowerCase();

    const matchingItems = gd.data
        .map((trace, index) => {{
            const topic = trace.name;
            const rank = Number(TOPIC_RANK[topic] || Infinity);
            const searchMatch = topicMatches(topic, query);

            return {{
                index,
                rank,
                searchMatch
            }};
        }})
        .filter(item => item.searchMatch)
        .sort((a, b) => a.rank - b.rank)

    totalPages = Math.max(1, Math.ceil(matchingItems.length / itemsPerPage));
    if (currentPage > totalPages) currentPage = totalPages;

    const start = (currentPage - 1) * itemsPerPage;
    const pageItems = matchingItems.slice(start, start + itemsPerPage);

    const selectedIndexes = new Set(pageItems.map(item => item.index));

    const visibilities = gd.data.map((_, index) =>
        selectedIndexes.has(index) ? true : false
    );

    if (pageInfo) pageInfo.textContent = `Page ${{currentPage}} of ${{totalPages}}`;
    if (prevBtn) prevBtn.disabled = currentPage <= 1;
    if (nextBtn) nextBtn.disabled = currentPage >= totalPages;

    if (info) {{
        info.textContent =
            `Showing ${{pageItems.length}} of ${{matchingItems.length}} matching topics`;
    }}

    Plotly.restyle(gd, {{ visible: visibilities }});
}}

function applyYMode() {{
    const gd = document.getElementById("all-topics-plot");
    if (!gd || !gd.data || gd.data.length === 0) return;

    if (showCount) {{
        const newY = gd.data.map(trace => trace.customdata.map(d => d[0]));
        const newTemplates = gd.data.map(() =>
            "<b>%{{fullData.name}}</b><br>Year: %{{x}}<br>Count: %{{y:,}}<extra></extra>"
        );
        Plotly.restyle(gd, {{ y: newY, hovertemplate: newTemplates }});
        Plotly.relayout(gd, {{ "yaxis.title.text": "Count" }});
    }} else {{
        const newY = gd.data.map(trace => trace.customdata.map(d => d[1]));
        const newTemplates = gd.data.map(() =>
            "<b>%{{fullData.name}}</b><br>Year: %{{x}}<br>% of topic total: %{{y:.4f}}<br>Count: %{{customdata[0]:,}}<extra></extra>"
        );
        Plotly.restyle(gd, {{ y: newY, hovertemplate: newTemplates }});
        Plotly.relayout(gd, {{ "yaxis.title.text": "% of topic's mentions" }});
    }}
}}

function waitForPlotAndApply(attemptsLeft = 120) {{
    const gd = document.getElementById("all-topics-plot");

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
