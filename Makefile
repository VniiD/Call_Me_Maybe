PYTHON := uv run python
VENV := $(PWD)/.venv
ARGS ?=

.PHONY: install run debug clean lint lint-strict test

install:
	env -u VIRTUAL_ENV VIRTUAL_ENV=$(VENV) UV_PROJECT_ENVIRONMENT=$(VENV) uv sync --link-mode=copy

run:
	VIRTUAL_ENV=$(VENV) UV_PROJECT_ENVIRONMENT=$(VENV) $(PYTHON) -m src $(ARGS)

debug:
	VIRTUAL_ENV=$(VENV) UV_PROJECT_ENVIRONMENT=$(VENV) $(PYTHON) -m pdb -m src $(ARGS)

clean:
	find . -type d \( -name __pycache__ -o -name .mypy_cache -o -name .pytest_cache \) -not -path "./.venv/*" -prune -exec rm -rf {} +
	rm -rf data/output

lint:
	env -u VIRTUAL_ENV VIRTUAL_ENV=$(VENV) UV_PROJECT_ENVIRONMENT=$(VENV) uv run flake8 src tests
	env -u VIRTUAL_ENV VIRTUAL_ENV=$(VENV) UV_PROJECT_ENVIRONMENT=$(VENV) uv run mypy src tests --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

lint-strict:
	env -u VIRTUAL_ENV VIRTUAL_ENV=$(VENV) UV_PROJECT_ENVIRONMENT=$(VENV) uv run flake8 src tests
	env -u VIRTUAL_ENV VIRTUAL_ENV=$(VENV) UV_PROJECT_ENVIRONMENT=$(VENV) uv run mypy src tests --strict

test:
	env -u VIRTUAL_ENV VIRTUAL_ENV=$(VENV) UV_PROJECT_ENVIRONMENT=$(VENV) uv run python -m pytest -q

