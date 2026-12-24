PY ?= .venv/bin/python

.PHONY: setup data bars signals txo figures crossmarket all test lint

setup:        ## create the virtual environment and install the package
	python3 -m venv .venv && $(PY) -m pip install -e ".[dev]"

data:         ## download TAIFEX ticks (last 30 trading days) and Yahoo prices
	$(PY) scripts/download_data.py

bars:         ## tick files -> one-minute bars
	$(PY) scripts/build_bars.py

signals:      ## option panels (tick-synchronous IVs) + rolling smile calibrations
	$(PY) scripts/build_txo_signals.py

txo:          ## grid search in-sample, out-of-sample evaluation, ablations
	$(PY) scripts/run_txo_backtest.py

figures:      ## TXO diagnostic figures (in-sample data only)
	$(PY) scripts/make_txo_figures.py

crossmarket:  ## TSMC: CDF vs ADR intraday spread, ADR premium and overnight lead-lag
	$(PY) scripts/run_cross_listing.py

all: data bars signals txo figures crossmarket

test:
	$(PY) -m pytest -q

lint:
	$(PY) -m ruff check src scripts tests && $(PY) -m ruff format --check src scripts tests
