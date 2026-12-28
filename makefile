.PHONY: install test data quick models all

RUN = uv run python main.py --steps

install:
	uv sync

test:
	uv run python -m unittest discover -s tests -t .

data:
	$(RUN) download
	$(RUN) bronze
	$(RUN) silver
	$(RUN) split
	$(RUN) wikidata
	$(RUN) enrich

quick: data
	$(RUN) baseline
	$(RUN) linear
	$(RUN) linear_enriched

models:
	$(RUN) baseline
	$(RUN) linear
	$(RUN) rf
	$(RUN) gbt
	$(RUN) linear_enriched
	$(RUN) rf_enriched
	$(RUN) gbt_enriched
	$(RUN) linear_history
	$(RUN) rf_history
	$(RUN) gbt_history
	$(RUN) linear_combined
	$(RUN) rf_combined
	$(RUN) gbt_combined
	$(RUN) curves
	$(RUN) bootstrap
	$(RUN) dashboard

all: data models