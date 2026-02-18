PY ?= .venv/bin/python
PIP ?= .venv/bin/pip
SHELL := /usr/bin/env bash

CONFIG ?= configs/full.yaml
VENV := .venv
PYTHON := $(VENV)/bin/python
PYTHONPATH := src

.PHONY: setup data train eval report all clean

setup:
	@# venv bootstrap: host may lack ensurepip and system pip may be PEP668-managed
	@if [ -d .venv ] && [ ! -x .venv/bin/python ]; then rm -rf .venv; fi
	@if [ ! -d .venv ]; then python3 -m venv --without-pip .venv; fi
	@if [ ! -x .venv/bin/pip ]; then python3 -c "import pathlib,urllib.request; p=pathlib.Path('.venv/get-pip.py'); p.parent.mkdir(parents=True,exist_ok=True); urllib.request.urlretrieve('https://bootstrap.pypa.io/get-pip.py', p)"; .venv/bin/python .venv/get-pip.py; fi
	bash scripts/setup_env.sh

data: setup
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m librispeech_uncertainty_conformer.data_prep --config $(CONFIG)

train: setup data
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m librispeech_uncertainty_conformer.trainer --config $(CONFIG)

eval: setup
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m librispeech_uncertainty_conformer.evaluate --config $(CONFIG)

report: setup
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m librispeech_uncertainty_conformer.report --config $(CONFIG) --results artifacts/results.json --output artifacts/report.md

all: setup data train eval report

clean:
	rm -rf artifacts/checkpoints artifacts/logs artifacts/tmp
