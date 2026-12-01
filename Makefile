# Shortcuts for the `themes` command (see `themes --help`).
# Every target is one `themes <stage> --config $(CONFIG)` call; file
# locations come from the config, so a different corpus or a second run
# only needs a different YAML:  make post CONFIG=configs/my_corpus.yaml

CONFIG ?= configs/arxiv_csai.yaml
THEMES  = python3 -m research_themes.cli
SAMPLE_ROWS ?= 2000
FORCE ?=

STAGES = collect preprocess topics dtm refine discover classify keywords \
         counts figures topic-figure analyze post run check \
         stability-repeats stability

.PHONY: install quicktest validation_samples help $(STAGES)

install:
	pip install -e .

$(STAGES):
	$(THEMES) $@ --config $(CONFIG)

# End-to-end smoke test on a small random sample (needs the raw corpus
# CSV and OPENAI_API_KEY; costs well under a dollar).
quicktest:
	$(THEMES) quicktest --rows $(SAMPLE_ROWS)

# Random samples of the pipeline outputs with empty judgment columns for
# hand-labeling. Existing sheets are
# never overwritten unless FORCE=1.
validation_samples:
	python3 -m research_themes.scripts.validation.make_validation_samples $(if $(FORCE),--force,)

help:
	@$(THEMES) --help

# Earlier target names, kept so existing notes and notebooks still work.
.PHONY: global refine_global discover_themes analysis all pipeline
global:          ; $(THEMES) topics   --config $(CONFIG)
refine_global:   ; $(THEMES) refine   --config $(CONFIG)
discover_themes: ; $(THEMES) discover --config $(CONFIG)
analysis:        ; $(THEMES) analyze  --config $(CONFIG)
all: refine discover classify keywords post
pipeline: run
