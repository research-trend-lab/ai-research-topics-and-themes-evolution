# Analyzing the Evolution of AI Research Themes with Topic Modeling and LLMs

Code, data and results for the paper of the same name: a study of 149,660 arXiv `cs.AI` abstracts (2015–2025), packaged as a pipeline that can be pointed at another research corpus.

The pipeline collects abstracts, finds fine-grained topics with BERTopic, consolidates them into a taxonomy of about 20 research themes with an LLM, assigns one or more themes to every paper, extracts keywords from every abstract, and produces the count tables, figures, and co-occurrence, growth and burst analyses.

## Repository structure

```
.
├── data/                     corpus files (not in git; see Data below)
├── notebooks/
│   ├── full_pipeline.ipynb             one notebook that runs the whole pipeline (Colab or local)
│   ├── topic_modeling.ipynb            BERTopic global model + DTM (Colab GPU)
│   └── keyword_extraction.ipynb        per-abstract keyword extraction (vLLM, Qwen2.5-7B)
├── outputs/
│   ├── global/               pipeline results (see Results below)
│   ├── figures/              interactive HTML figures
│   ├── dataset/              arXiv id, date, themes and keywords for every paper
│   ├── validation/           the hand-reviewed validation sheet
│   └── stability/            repeated classifications of a fixed sample
├── research_themes/          the installable package
│   ├── cli.py                the `themes` command (one sub-command per stage)
│   ├── data_collection/      arXiv API collector + preprocessing
│   ├── topic_modeling/       BERTopic global model + DTM (local variants of the notebook)
│   ├── topic_refinement/     LLM topic-label refinement
│   ├── theme_discovery/      LLM consolidation of topics into theme categories
│   ├── classification/       per-paper theme assignment
│   ├── keywords/             per-abstract keyword extraction
│   ├── llm/                  LLM backends (OpenAI-compatible, OpenAI Batch, vLLM)
│   ├── analysis/             count matrices + convergence/lifecycle/burst analyses
│   ├── graph/                Plotly HTML figure builders
│   └── scripts/              small stage wrappers, validation, stability, data release
├── configs/                  one settings YAML per data source
├── pyproject.toml
├── LICENSE                   MIT, for the code
├── LICENSE-DATA              CC BY 4.0, for the data and results
├── Makefile                  shortcuts for the `themes` command
└── requirements.txt          exact versions used for the paper
```

## Data

The dataset linking each of the 149,660 arXiv identifiers to its themes and keywords is in the repository: `outputs/dataset/arxiv_csai_themes_keywords.csv`.

Files too large for git are attached to the [`v1.0-paper-data` release](https://github.com/research-trend-lab/ai-research-topics-and-themes-evolution/releases/tag/v1.0-paper-data):

| File | Contents |
|---|---|
| `cs.AI.csv` | the corpus: title, authors, abstract, date |
| `arxiv_csai_full.csv` | the dataset above plus title, authors and abstract |
| `papers_categorized.csv` | per-paper theme assignments |
| `final_keywords.csv` | per-abstract keywords |
| `data_with_topics.csv` | per-paper BERTopic topic assignments |

To rerun stages on the published corpus, place `cs.AI.csv` in `data/raw/` and the other three pipeline files in `outputs/global/`.

## Quick start: use it on your own corpus

```
pip install git+https://github.com/research-trend-lab/ai-research-topics-and-themes-evolution
themes init --out configs/my_corpus.yaml     # write a starter settings file
# edit it: point source.raw_csv at a CSV with title, abstract and date columns
themes run --config configs/my_corpus.yaml   # every stage, in order
```

Each stage is also its own command (`themes preprocess`, `themes topics`, `themes refine`, `themes discover`, `themes classify`, `themes keywords`, `themes counts`, `themes figures`, `themes analyze`); `themes --help` lists them. Paths in the settings file are relative to the directory you run from. The `make` targets used below are shortcuts for the same commands (`make classify` = `themes classify --config $(CONFIG)`).

## Configuration: one YAML per data source

All settings live in `configs/arxiv_csai.yaml` (selected with `CONFIG=...` on any make target). It defines the source CSV and its column names (`text_col`, `date_col`, `title_col`), the year range, output paths, and the LLM backend. To reuse the pipeline on a different data source: write a collector that emits a CSV with those columns, copy the YAML, and run the same make targets with `CONFIG=configs/my_source.yaml`. Nothing downstream of collection is source-specific.

### LLM models and backend (all four LLM stages)

Every LLM stage's model is set in the config's `llm:` section. "Classification" always means theme classification: assigning themes from the taxonomy to each paper. Keyword extraction is a separate stage with its own model.

| Stage | Config key | Default |
|---|---|---|
| Topic refinement (`make refine_global`) | `llm.refinement.model` | `gpt-5.6-luna` |
| Theme discovery (`make discover_themes`) | `llm.discovery.batch_model` / `merge_model` / `desc_model` | `gpt-5.6-luna` |
| Taxonomy size | `llm.discovery.num_categories` (substantive themes; "Other / General" added on top) | `20` |
| Theme classification (`make classify`) | `llm.classification.model` | `gpt-5.6-luna` (Batch API) |
| Keyword extraction (`make keywords`) | `llm.keywords.model` | `Qwen/Qwen2.5-7B-Instruct` |

All four share the top-level `llm.base_url` / `llm.api_key_env`, so switching provider (OpenAI, Ollama, a vLLM server) switches it for every stage at once; the per-stage keys let each stage use a different model on that provider.

The `llm:` section also picks how the per-document stages run — all unattended:

- **OpenAI API** — `backend: openai` with any OpenAI model.
- **OpenAI Batch API** — `backend: openai_batch`; one batch per chunk, resumable.
- **Open-weight model through Ollama** — `backend: openai`, `base_url: http://localhost:11434/v1`, `model: qwen2.5:7b` or `llama3.1:8b`.
- **vLLM server** — `backend: openai`, `base_url: http://<host>:8000/v1`.
- **In-process vLLM** — `backend: vllm` (Linux with an NVIDIA GPU).
- **Colab notebooks** — the same prompts run by hand on a hosted GPU (`notebooks/topic_modeling.ipynb`, `notebooks/keyword_extraction.ipynb`).

## Run everything from one notebook

`notebooks/full_pipeline.ipynb` orchestrates the entire pipeline (collect through analyses) by driving the same `make` targets. It works on Colab and locally. Each stage has an on/off switch, and `QUICK_TEST = True` runs the whole flow on a small sample into separate output folders.

## Pipeline

| Stage | Command | Key output (in `outputs/global/`) |
|---|---|---|
| 1. Collect | `make collect` | `data/raw/cs.AI.csv` |
| 2. Preprocess | `make preprocess` | `data/processed/cs.AI_clean.csv` |
| 3. Topic modeling | `make global` (local) or `topic_modeling.ipynb` (Colab GPU) | `model/`, `topics.csv`, `data_with_topics.csv` |
| 3b. Topics over time | `make dtm` (pure counting — no trained model needed) | `dtm_topics_over_time.csv` |
| 3c. Topic label refinement | `make refine_global` (needs `OPENAI_API_KEY`) | `refined_topics.csv` |
| 4. Theme discovery | `make discover_themes` (needs `OPENAI_API_KEY`) | `category_map.json`, `category_descriptions.json` |
| 5. Theme classification | `make classify` (backend from config) | `papers_categorized.csv` |
| 5b. Keyword extraction | `make keywords` (backend from config) | `final_keywords.csv` |
| 6. Count matrices | `make counts` | `theme_trends.csv`, `keyword_trends.csv`, `data_yearly_counts.csv/.png` |
| 7. Figures | `make figures` | `global_category_trend.html`, `global_category_proportion.html`, `global_keyword_trends.html` |
| 8. Analyses | `make analysis` | `results_convergence/`, `results_lifecycle/`, `results_bursts/` |

- `make post` = stages 6–8 in one shot.
- `make all` = stages 3c–8 fully unattended (requires `topics.csv` from stage 3 and an LLM backend configured).
- `make pipeline` = stages 2–8 in one command (raw CSV → everything, local topic modeling included), ending with an artifact checklist.
- `make help` prints the same sequence.
- Stages 5/5b are chunked and resumable: re-running skips completed chunks (`category_chunks/`, `keyword_chunks/`).

## Validation and stability

**Theme assignments.** 200 papers were drawn at random from the classified corpus. For each paper, a reviewer judged every assigned theme as `direct` (a main subject of the paper), `indirect` (related, but not a main subject) or `none` (wrong), and marked whether the assigned themes missed the paper's main topic. The reviewed sheet is `outputs/validation/validation_theme_assignments.csv`.

| Measure | Definition | Result |
|---|---|---|
| Strict precision | direct ÷ all judged labels | 95.4% [93.5, 97.2] |
| Lenient precision | (direct + indirect) ÷ all judged labels | 97.4% [95.8, 98.8] |
| Main topic missed | papers whose assigned themes miss the main topic | 1 of 200 |

The 200 papers carry 504 labels (481 direct, 10 indirect, 13 none). Brackets are 95% intervals from a bootstrap over papers. To reproduce:

```
python -m research_themes.scripts.validation.score_validation outputs/validation/validation_theme_assignments.csv
```

`make validation_samples` draws fresh blank sheets from your own outputs for the same procedure.

**Stability of theme classification.** A fixed sample of 1,000 papers (`outputs/stability/sample_papers.csv`) was classified five times with the same model and taxonomy, each time assigning the single most relevant theme. The mean pairwise adjusted Rand index between the five runs is 0.82 (range 0.80–0.84). The label files are in `outputs/stability/classifier_repeats/`; `themes stability` recomputes the figure and `themes stability-repeats` reruns the classification.

## Testing the pipeline

One command runs the pipeline end to end on a small random sample of the corpus (2,000 rows by default) using the OpenAI API:

```
make quicktest
```

It needs `data/raw/cs.AI.csv` present and `OPENAI_API_KEY` in the environment or `.env`. Results go to `outputs/sample/`, separate from the full results, and the run ends with a checklist of expected files. `SAMPLE_ROWS=500 make quicktest` uses a smaller sample. The analyses (stage 8) are skipped because growth-model fits are not meaningful on a sample this small.

On Colab, the equivalent is `notebooks/full_pipeline.ipynb` with `QUICK_TEST = True`.

## Setup (any OS)

```
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .                 # installs the package and the `themes` command
```

**GPU note for local topic modeling (`make global`).** The embedding device is chosen by `modeling.device` in the config — `auto` (default) picks CUDA on an NVIDIA machine, MPS on Apple Silicon, CPU otherwise, so the same command runs on Linux, Windows, and macOS. On Linux/Windows with an NVIDIA GPU, install the CUDA build of PyTorch first, then the rest:

```
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -e .
```

The Colab notebook (`topic_modeling.ipynb`) has its own CUDA setup for the same stage.

LLM stages read `OPENAI_API_KEY` (or the variable named by `llm.api_key_env`) from the environment or a `.env` file. The Ollama and vLLM backends need no key.

## Results (outputs/global)

- `topics.csv` — BERTopic output: 761 topics plus the outlier row, with representative terms
- `refined_topics.csv` — LLM-refined topic labels and summaries
- `dtm_topics_over_time.csv` — topic × year frequencies
- `topic_batches/`, `batch_category_results.json`, `global_topic_categories.json` — intermediate files of theme discovery
- `category_map.json`, `category_descriptions.json` — the theme taxonomy and the definition of each theme
- `theme_trends.csv` — theme × year assignment counts
- `keyword_trends.csv` — keyword × year counts
- `data_yearly_counts.csv/.png` — papers per year
- `results_convergence/` — themes per paper, NPMI for every theme pair by period, and each pair's share of the growth in co-assignments
- `results_lifecycle/` — growth-model backtests and 2026–27 projections for all themes
- `results_bursts/` — Kleinberg bursts, surge z-scores, ignition ranking

`papers_categorized.csv`, `final_keywords.csv` and `data_with_topics.csv` are produced in the same folder but are distributed through the release (see Data).

The prompts for the four LLM stages are in `research_themes/topic_refinement/refiner.py`, `theme_discovery/discover_category.py`, `classification/run_classification.py` and `keywords/run_extraction.py`.

## License

- **Code** (the `research_themes/` package, configs, notebooks, Makefile): MIT, see `LICENSE`.
- **Data and results** (everything under `outputs/` and the files attached to the data release): Creative Commons Attribution 4.0 International (CC BY 4.0), see `LICENSE-DATA`.
- **arXiv material.** The titles, author lists and abstracts in the corpus files come from arXiv, which makes its metadata available under CC0 1.0. The CC BY licence above covers what this project adds: theme assignments, keywords, the taxonomy and the analysis results.

Copyright (c) 2026 Alefew Yimam, Garry Weiss, Yijun Zhao.
