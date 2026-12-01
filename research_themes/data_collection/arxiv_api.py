import arxiv
import pandas as pd
import time
import os
import calendar

MAX_RETRY = 5
# FETCH WITH RETRY + RESUME
def fetch_all_arxiv_papers(query, output_file):
    client = arxiv.Client(
        page_size=100,        # safer than 2000
        delay_seconds=5.0,    # safer than 3
        num_retries=MAX_RETRY
    )

    search = arxiv.Search(
        query=query,
        max_results=float('inf'),
        sort_by=arxiv.SortCriterion.SubmittedDate
    )

    
    # RESUME: load existing data
    existing_urls = set()
    all_data = []

    if os.path.exists(output_file):
        print(f"Resuming from {output_file}")
        df_existing = pd.read_csv(output_file)

        if not df_existing.empty:
            existing_urls = set(df_existing["URL"])
            all_data = df_existing.to_dict("records")

        print(f"Loaded {len(existing_urls)} existing papers")

    print(f"\nFetching: {query}")
    print(f"Saving to: {output_file}")

    for attempt in range(MAX_RETRY):
        try:
            for i, result in enumerate(client.results(search)):

                # Skip duplicates (resume support)
                if result.entry_id in existing_urls:
                    continue

                all_data.append({
                    "Published Date": result.published.date(),
                    "Title": result.title,
                    "Authors": ", ".join([a.name for a in result.authors]),
                    "Abstract": result.summary.replace('\n', ' '),
                    "URL": result.entry_id,
                    "Primary Category": result.primary_category
                })

                existing_urls.add(result.entry_id)

                # Progress log
                if len(all_data) % 100 == 0:
                    print(f"Collected {len(all_data)} papers...")

                # Save incrementally every 500
                if len(all_data) % 500 == 0:
                    pd.DataFrame(all_data).to_csv(output_file, index=False)

            # SUCCESS → exit retry loop
            break

        except Exception as e:
            print(f"Attempt {attempt+1} failed: {e}")

            if "429" in str(e):
                wait = 60 * (attempt + 1)
                print(f"⏳ Rate limited → waiting {wait}s...")
                time.sleep(wait)

            elif "500" in str(e):
                print("Server error → retrying...")
                time.sleep(30)

            else:
                print("Unexpected error → skipping")
                break

    
    # FINAL SAVE
    
    if all_data:
        df = pd.DataFrame(all_data)
        df["Published Date"] = pd.to_datetime(df["Published Date"])
        df = df.sort_values(by="Published Date", ascending=False)

        df.to_csv(output_file, index=False)
        print(f"Saved {len(df)} papers → {output_file}")
    else:
        print("No data collected.")



def fetch_by_month(start_year=2015, end_year=2025, category="cs.LG"):
    category_folder = f"arxiv_data/{category}"
    os.makedirs(category_folder, exist_ok=True)

    for year in range(start_year, end_year + 1):
        for month in range(1, 13):

            last_day = calendar.monthrange(year, month)[1]

            start = f"{year}{month:02d}010000"
            end   = f"{year}{month:02d}{last_day:02d}2359"

            query = f"cat:{category} AND submittedDate:[{start} TO {end}]"

            output_file = f"{category_folder}/{category.replace('.', '_')}_{year}_{month:02d}.csv"

            # Skip completed files
            if os.path.exists(output_file):
                try:
                    df = pd.read_csv(output_file)
                    if len(df) > 0:
                        print(f"⏭️ Skipping completed: {output_file}")
                        continue
                except:
                    pass

            fetch_all_arxiv_papers(query, output_file)

            # Rate limit protection
            time.sleep(20)

def merge_category_csv(category, output_file=None):
    category_folder = f"arxiv_data/{category}"

    if output_file is None:
        output_file = f"{category}.csv"

    files = [
        os.path.join(category_folder, f)
        for f in os.listdir(category_folder)
        if f.endswith(".csv")
    ]

    df_list = []
    for file in files:
        try:
            df_list.append(pd.read_csv(file))
        except:
            print(f"Skipping corrupted file: {file}")

    if df_list:
        merged = pd.concat(df_list, ignore_index=True)

        # Remove duplicates
        merged = merged.drop_duplicates(subset=["URL"])

        merged.to_csv(output_file, index=False)
        print(f"{category} → {output_file} ({len(merged)} papers)")
    else:
        print(f"No files found for {category}")

# MERGE ALL FILES
def merge_all_csv(output_file="merged_arxiv.csv"):
    folder = "arxiv_data"
    files = [os.path.join(folder, f) for f in os.listdir(folder) if f.endswith(".csv")]

    df_list = []
    for file in files:
        try:
            df_list.append(pd.read_csv(file))
        except:
            print(f"Skipping corrupted file: {file}")

    if df_list:
        merged = pd.concat(df_list, ignore_index=True)

        # Remove duplicates
        merged = merged.drop_duplicates(subset=["URL"])

        merged.to_csv(output_file, index=False)
        print(f"Final dataset → {output_file} ({len(merged)} papers)")
    else:
        print("No files found.")



# MAIN
def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Collect arXiv papers per category, month by month, with resume."
    )
    parser.add_argument("--config", default=None,
                        help="Pipeline settings YAML (categories/years read from it)")
    parser.add_argument("--categories", nargs="+", default=None,
                        help="arXiv categories, e.g. cs.AI cs.LG (overrides config)")
    parser.add_argument("--start-year", type=int, default=None)
    parser.add_argument("--end-year", type=int, default=None)
    args = parser.parse_args()

    categories, start_year, end_year = args.categories, args.start_year, args.end_year
    if None in (categories, start_year, end_year):
        from research_themes.config import load_config
        cfg = load_config(args.config)
        categories = categories or cfg["collection"]["categories"]
        start_year = start_year or cfg["source"]["start_year"]
        end_year = end_year or cfg["source"]["end_year"]

    for cat in categories:
        print(f"\nProcessing category: {cat}")
        fetch_by_month(start_year, end_year, cat)
        merge_category_csv(cat)


if __name__ == "__main__":
    main()
