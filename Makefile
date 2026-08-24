.DEFAULT_GOAL := help
VENV ?= .venv
PY := $(VENV)/bin/python

.PHONY: help install dev test lint fmt typecheck run demo bench validate docker up down clean

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-12s\033[0m %s\n", $$1, $$2}'

$(VENV):
	python3 -m venv $(VENV)

install: $(VENV) ## Install the package and dev dependencies
	$(VENV)/bin/pip install -q --upgrade pip
	$(VENV)/bin/pip install -q -e ".[dev]"

test: ## Run the test suite
	$(PY) -m pytest -q

cov: ## Run tests with a coverage report
	$(PY) -m pytest --cov=switchboard --cov-report=term-missing

lint: ## Lint
	$(VENV)/bin/ruff check .

fmt: ## Auto-fix lint findings
	$(VENV)/bin/ruff check . --fix

typecheck: ## Static types
	$(VENV)/bin/mypy switchboard

validate: ## Validate both shipped routing policies
	$(PY) -m switchboard.cli validate routing.yaml
	$(PY) -m switchboard.cli validate routing.demo.yaml

run: ## Run against routing.yaml (needs provider keys)
	SWITCHBOARD_CONFIG_PATH=routing.yaml $(PY) -m switchboard.cli serve --reload

demo: ## Run the zero-credential demo on :8080
	SWITCHBOARD_CONFIG_PATH=routing.demo.yaml SWITCHBOARD_REDIS_URL= \
	SWITCHBOARD_JSON_LOGS=false $(PY) -m switchboard.cli serve

bench: ## Drive synthetic traffic and report cache savings
	SWITCHBOARD_CONFIG_PATH=routing.demo.yaml SWITCHBOARD_REDIS_URL= \
	SWITCHBOARD_JSON_LOGS=false $(PY) -m switchboard.cli bench --n 300 --duplicate-rate 0.45

up: ## Boot the full stack (gateway + redis)
	docker compose up --build

down: ## Tear the stack down
	docker compose down -v

clean: ## Remove build and cache artefacts
	rm -rf $(VENV) .pytest_cache .ruff_cache .mypy_cache htmlcov .coverage
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
