PY ?= python
JOBS ?= 2

.PHONY: all test data experiments summary figures quick clean

all: experiments summary figures

test:
	$(PY) -m pytest -q tests

data:
	$(PY) scripts/generate_data.py --replicates 10 --outdir data

experiments:
	$(PY) scripts/run_experiments.py --replicates 10 --jobs $(JOBS) --outdir results

summary:
	$(PY) scripts/summarize.py --indir results

figures:
	$(PY) scripts/make_figures.py --indir results --outdir figures

quick:
	$(PY) scripts/run_experiments.py --replicates 2 --rounds 10 --quick --outdir results_quick
	$(PY) scripts/summarize.py --indir results_quick
	$(PY) scripts/make_figures.py --indir results_quick --outdir results_quick/figures

clean:
	rm -rf results_quick data
