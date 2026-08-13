.DEFAULT_GOAL := help

PYTHON    := .venv/bin/python
PIP       := .venv/bin/pip
CLI       := .venv/bin/prompt-wizard
NODE      := node

CONFIG    := config.yaml
PORT      ?= 8000
HOST      ?= 127.0.0.1
DB        ?= prompt_wizard.db

.PHONY: help install setup serve serve-dev wizard eval wizard-eval \
        test test-static lint lint-fix typecheck check clean reset-db

help: ## Lista os alvos disponíveis
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

setup: ## Cria o ambiente virtual e instala o pacote com deps de dev
	@test -d .venv || python3 -m venv .venv
	$(PIP) install -e ".[dev]"

install: ## Instala o pacote (modo editável) e deps de dev no venv
	$(PIP) install -e ".[dev]"

serve: ## Sobe o servidor web (usa config.yaml, porta de PORT ou 8000)
	$(CLI) wizard-serve --host $(HOST) --port $(PORT) --config $(CONFIG) --db $(DB)

serve-dev: ## Sobe o servidor web com auto-reload (desenvolvimento)
	$(CLI) wizard-serve --host $(HOST) --port $(PORT) --config $(CONFIG) --db $(DB) --reload

wizard: ## Gera um prompt otimizado (use DESIRED="...")
	$(CLI) wizard --desired-output "$(DESIRED)" --config $(CONFIG) --db $(DB)

eval: wizard-eval ## Apelido para wizard-eval

wizard-eval: ## Avalia um modelo contra um CSV (use CSV="caminho.csv")
	$(CLI) wizard-eval --csv "$(CSV)" --config $(CONFIG) --db $(DB)

test: ## Roda a suíte pytest completa
	$(PYTHON) -m pytest tests/ -q

test-static: ## Roda os testes de frontend (node:test)
	$(NODE) --test src/prompt_wizard/static/utils.test.mjs

lint: ## Verifica estilo (ruff check)
	$(PYTHON) -m ruff check src/prompt_wizard/ tests/

lint-fix: ## Corrige problemas de estilo automaticamente
	$(PYTHON) -m ruff check --fix src/prompt_wizard/ tests/

typecheck: ## Verifica tipos (mypy --strict)
	$(PYTHON) -m mypy --strict src/prompt_wizard/ tests/

check: ## Roda todos os gates (lint + typecheck + testes)
	$(MAKE) lint typecheck test test-static

reset-db: ## Apaga o banco SQLite local
	rm -f $(DB)

clean: ## Remove caches e artefatos
	rm -rf .pytest_cache .mypy_cache .ruff_cache __pycache__
	find src tests -name '__pycache__' -type d -exec rm -rf {} + 2>/dev/null || true