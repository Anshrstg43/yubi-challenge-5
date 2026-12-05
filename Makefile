PYTHON ?= $(shell if [ -x .venv/bin/python ]; then echo .venv/bin/python; else echo python3; fi)
PYTEST ?= $(shell if [ -x .venv/bin/pytest ]; then echo .venv/bin/pytest; else echo pytest; fi)

.PHONY: setup test run run-baseline run-adversarial clean

setup:
	python3 -m venv .venv
	.venv/bin/pip install --no-cache-dir -r requirements.lock

test:
	PYTHONPATH=src $(PYTEST) -v

run:
	PYTHONPATH=src $(PYTHON) -m apms.cli --accounts 50 --days 504 --scenario stress_crisis --adversarial

run-baseline:
	PYTHONPATH=src $(PYTHON) -m apms.cli --accounts 50 --days 504 --scenario baseline

clean:
	rm -rf outputs/*.html outputs/*.json .pytest_cache
