# Prompt Wizard Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Implementar a ferramenta Prompt Wizard (gerar prompt via ciclo de agentes + avaliar modelo via CSV) conforme design e spec aprovados.

**Architecture:** FastAPI (REST + SSE) com engine de orquestração async em background task; agentes e runner via `litellm`; persistência SQLite via SQLModel; CLI Typer reutilizando os mesmos services; SPA vanilla JS servida pelo FastAPI.

**Tech Stack:** Python 3.11+, FastAPI, uvicorn, litellm, SQLModel, SQLite (aiosqlite), Typer, PyYAML, pytest, httpx (MockTransport/mock), sse-starlette.

---

## Fase 0 — Scaffold

### Task 1: Estrutura do projeto e dependências

**Files:**
- Create: `pyproject.toml`
- Create: `.gitignore`
- Create: `src/prompt_wizard/__init__.py`
- Create: `src/prompt_wizard/main.py`
- Create: `src/prompt_wizard/config.example.yaml` (renomeado depois para config.yaml)
- Create: `config.example.yaml` (no root, referenciado pelo CLI/API)
- Create: `tests/__init__.py`

**Step 1: Escrever pyproject.toml**

```toml
[project]
name = "prompt-wizard"
version = "0.1.0"
description = "Ferramenta que gera automaticamente prompts de LLM e avalia modelos via CSV"
requires-python = ">=3.11"
dependencies = [
    "fastapi>=0.115",
    "uvicorn[standard]>=0.30",
    "litellm>=1.40",
    "sqlmodel>=0.0.22",
    "aiosqlite>=0.20",
    "typer>=0.12",
    "pyyaml>=6.0",
    "sse-starlette>=2.1",
]

[project.optional-dependencies]
dev = ["pytest>=8", "pytest-asyncio>=0.24", "httpx>=0.27"]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/prompt_wizard"]

[tool.pytest.ini_options]
asyncio_mode = "auto"
testpaths = ["tests"]
```

**Step 2: Criar diretório de código**

Run: `mkdir -p src/prompt_wizard && mkdir -p tests`

Expected: diretórios criados sem erro.

**Step 3: Criar arquivo vazio `main.py`** (fillable)

```python
def app_factory():
    raise NotImplementedError
```

**Step 4: Commit**

```bash
git add pyproject.toml .gitignore src/ tests/
git commit -m "scaffold: estrutura base do projeto"
```

---

## Fase 1 — Núcleo

### Task 2: Config loader

**Files:**
- Create: `src/prompt_wizard/config.py`
- Test: `tests/test_config.py`

**Step 1: Escrever teste**

```python
import pytest
from prompt_wizard.config import load_config

def test_load_config(tmp_path):
    cfgfile = tmp_path / "config.yaml"
    cfgfile.write_text("""
run_defaults:
  target_score: 85
  max_iterations: 5
profiles:
  orchestrator:
    provider: openai
    model: gpt-4o
  implementer:
    provider: openai
    model: gpt-4o-mini
  reviewer:
    provider: openai
    model: gpt-4o-mini
  target:
    provider: openai
    model: gpt-3.5-turbo
""")
    cfg = load_config(str(cfgfile))
    assert cfg["run_defaults"]["target_score"] == 85
    assert cfg["profiles"]["implementer"]["model"] == "gpt-4o-mini"

def test_load_config_missing_file():
    with pytest.raises(FileNotFoundError):
        load_config("nao_existe.yaml")

def test_load_config_defaults():
    cfg = load_config("config.example.yaml")
    assert cfg["run_defaults"]["target_score"] >= 0
```

**Step 2: Rodar teste para ver falhar**

Run: `pytest tests/test_config.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'prompt_wizard.config'`)

**Step 3: Implementar config.py**

```python
from pathlib import Path
import yaml

def load_config(path: str) -> dict:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config não encontrado: {path}")
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f)
```

**Step 4: Rodar teste para passar**

Run: `pytest tests/test_config.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git add src/prompt_wizard/config.py tests/test_config.py
git commit -m "core: loader de config YAML"
```

### Task 3: Modelos SQL (SQLModel)

**Files:**
- Create: `src/prompt_wizard/models.py`
- Test: `tests/test_models.py`

**Step 1: Escrever teste**

```python
from prompt_wizard.models import Run, Iteration, Event, Evaluation, EvaluationRow

def test_run_model_fields():
    r = Run(status="pending")
    assert r.status == "pending"

def test_iteration_score_defaults():
    it = Iteration()
    assert it.score is None

def test_eval_model_fields():
    e = Evaluation()
    assert e.status == "pending"
```

**Step 2: Rodar teste para ver falhar**

Run: `pytest tests/test_models.py -v`
Expected: FAIL

**Step 3: Implementar models.py**

Modelos com campos conforme design: Run (id, status, desired_output, context_input, target_profile, max_iterations, target_score, created_at), Iteration (run_id, number, prompt, actual_output, score, feedback), Event (run_id, type, payload, order), Evaluation (id, run_id opcional, status, csv_path, target_profile, agregados), EvaluationRow (evaluation_id, row_number, input, expected, response, metrics, feedback). Status enums: `Status` com `pending/running/completed/failed/stopped`.

**Step 4: Rodar teste para passar**

Run: `pytest tests/test_models.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git add src/prompt_wizard/models.py tests/test_models.py
git commit -m "core: modelos SQL com SQLModel"
```

### Task 4: Métricas determinísticas

**Files:**
- Create: `src/prompt_wizard/metrics.py`
- Test: `tests/test_metrics.py`

**Step 1: Escrever teste**

```python
from prompt_wizard.metrics import levenshtein_ratio

def test_levenshtein_ratio_equal():
    assert levenshtein_ratio("abc", "abc") == 1.0

def test_levenshtein_ratio_completely_diff():
    assert levenshtein_ratio("abc", "xyz") < 0.5

def test_levenshtein_ratio_empty():
    assert levenshtein_ratio("", "") == 1.0
```

**Step 2: Rodar teste para ver falhar**

Run: `pytest tests/test_metrics.py -v`
Expected: FAIL

**Step 3: Implementar metrics.py**

Implementar `levenshtein_ratio(a, b)` normalizado (1 - dist/len max). Funções adicionais conforme design: `cosine_similarity` (embeddings via litellm embedding opcional, fallback determinístico), `rouge_l`. Para manter testável, embeddings podem ser injetados.

**Step 4: Rodar teste para passar**

Run: `pytest tests/test_metrics.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git add src/prompt_wizard/metrics.py tests/test_metrics.py
git commit -m "core: métricas determinísticas (levenshtein)"
```

### Task 5: LLM client (litellm)

**Files:**
- Create: `src/prompt_wizard/llm_client.py`
- Test: `tests/test_llm_client.py`

**Step 1: Escrever teste**

```python
from prompt_wizard.llm_client import LLMClient

def test_get_completion_returns_str():
    client = LLMClient()
    resp = client.complete(profile={"provider": "openai", "model": "gpt-4o-mini"}, messages=[{"role": "user", "content": "oi"}])
    assert isinstance(resp, str)
```

Nota: o teste usa mock via monkeypatch de `litellm`. Na prática, `LLMClient` deve expor método `complete` que chama `litellm.completion(model=..., messages=...)` e retorna `.choices[0].message.content`. Para testes, mockar diretamente `litellm.completion`.

**Step 2: Rodar teste para ver falhar**

Run: `pytest tests/test_llm_client.py -v`
Expected: FAIL

**Step 3: Implementar llm_client.py**

**Step 4: Rodar teste para passar**

Run: `pytest tests/test_llm_client.py -v`
Expected: PASS

**Commit:** `git commit -m "core: cliente LLM com litellm"`

### Task 6: Persistência (DB)

**Files:**
- Create: `src/prompt_wizard/db.py`
- Test: `tests/test_db.py`

**Step 1: Escrever teste**

```python
from prompt_wizard.db import init_db, add_run, get_run
import pytest

@pytest.mark.asyncio
async def test_add_and_get_run(tmp_path):
    await init_db(tmp_path / "test.db")
    run = await add_run(status="pending")
    fetched = await get_run(run.id)
    assert fetched.status == "pending"
```

**Step 2/3/4: TDD ciclo normal** — implementar `db.py` com SQLModel async (`SQLModel` + `aiosqlite`), helpers `add_run/get_run/list_runs` etc.

**Commit:** `git commit -m "core: camada de persistência SQLite"`

### Task 7: Parsers de agentes

**Files:**
- Create: `src/prompt_wizard/parsers.py`
- Test: `tests/test_parsers.py`

**Step 1: Escrever teste**

```python
from prompt_wizard.parsers import parse_reviewer_output, parse_implementer_output

def test_parse_reviewer_valid():
    raw = '{"score": 88, "feedback": "bom"}'
    assert parse_reviewer_output(raw) == {"score": 88, "feedback": "bom"}

def test_parse_reviewer_default_on_fail():
    assert parse_reviewer_output("não é json") == {"score": 0, "feedback": ""}

def test_parse_implementer_valid():
    raw = '{"prompt": "Escreva..."}'
    assert parse_implementer_output(raw)["prompt"] == "Escreva..."
```

**Step 2/3/4: TDD** — implementar parsers que extraem `prompt` (implementador) e `{score, feedback}` (revisor) de saídas JSON; com fallback para texto simples (score 0) quando não-parseável.

**Commit:** `git commit -m "core: parsers de saída dos agentes"`

---

## Fase 2 — Engine Modo 1

### Task 8: Orquestrador (state machine)

**Files:**
- Create: `src/prompt_wizard/orchestrator.py`
- Test: `tests/test_orchestrator.py`

**Step 1: Escrever teste**

```python
from prompt_wizard.orchestrator import should_stop

def test_should_stop_on_score_met():
    assert should_stop(score=90, target=85, iteration=1, max_iter=5) is True

def test_should_stop_on_max_iter():
    assert should_stop(score=50, target=85, iteration=5, max_iter=5) is True

def test_should_continue():
    assert should_stop(score=50, target=85, iteration=2, max_iter=5) is False
```

**Step 2/3/4: TDD** — implementar `should_stop(score, target, iteration, max_iter)` e a lógica de escolha do melhor prompt (`best_prompt`).

**Commit:** `git commit -m "engine: state machine do orquestrador"`

### Task 9: Runner (execução no modelo alvo)

**Files:**
- Create: `src/prompt_wizard/runner.py`
- Test: `tests/test_runner.py`

**Step 1/2/3/4: TDD** — runner que monta messages `[system: prompt candidato, user: context_input]` e chama `LLMClient` com profile `target`. Testar que retorna texto.

**Commit:** `git commit -m "engine: runner do modelo alvo"`

### Task 10: Agentes implementador + revisor

**Files:**
- Create: `src/prompt_wizard/agents.py`
- Test: `tests/test_agents.py`

**Step 1/2/3/4: TDD** — implementador: messages com saída desejada + contexto + feedback anterior → retorna prompt via `LLMClient` (parse via `parse_implementer_output`). Revisor: messages com saída real + deseja → retorna `{score, feedback}` via `parse_reviewer_output`. Um `AgentConfig` injetado para permitir mock.

**Commit:** `git commit -m "engine: agentes implementador e revisor"`

### Task 11: Fluxo de execução com retries/stop

**Files:**
- Create: `src/prompt_wizard/engine.py`
- Test: `tests/test_engine.py`

**Step 1/2/3/4: TDD** — engine que orquestra: iteração → runner → revisor → decide; aplica backoff (3 retries com delay incremental); respeita flag de stop. Testes: happy path converge; converge na última iteração; não converge; provider error → failed; stop manual → stopped; prompt inválido → retry 1x.

**Commit:** `git commit -m "engine: fluxo de execução com retries e stop"`

---

## Fase 3 — API Modo 1 + SSE

### Task 12: Endpoints REST de runs

**Files:**
- Create: `src/prompt_wizard/api.py`
- Test: `tests/test_api.py`

**Step 1/2/3/4: TDD** — `POST /api/runs` (payload com desired_output, context_input, overrides), `GET /api/runs`, `GET /api/runs/{id}`, `POST /api/runs/{id}/stop`. Usar `TestClient` com injeção de engine mockada (dependency injection). Retorna 202 com run criado; 404 para id inexistente; 422 para valores inválidos.

**Commit:** `git commit -m "api: endpoints de runs"`

### Task 13: SSE de progresso

**Files:**
- Modify: `src/prompt_wizard/api.py`
- Create: `src/prompt_wizard/sse.py`
- Test: `tests/test_sse.py`

**Step 1/2/3/4: TDD** — notifier em memória (`subscriber/publish`); endpoint `GET /api/runs/{id}/events` usando `sse-starlette` (EventSourceResponse). Eventos: `iteration_created`, `iteration_completed`, `run_stopped`, `run_failed`. Testes garantem eventos em ordem.

**Commit:** `git commit -m "api: streaming SSE de progresso"`

---

## Fase 4 — Modo 2 (CSV)

### Task 14: Parser CSV (convenção fixa)

**Files:**
- Create: `src/prompt_wizard/csv_parser.py`
- Test: `tests/test_csv_parser.py`

**Step 1: Escrever teste**

```python
from prompt_wizard.csv_parser import parse_csv

def test_parse_csv_valid(tmp_path):
    path = tmp_path / "input.csv"
    path.write_text("entrada,esperada\ntexto1,resp1\ntexto2,resp2\n")
    rows = parse_csv(str(path))
    assert len(rows) == 2
    assert rows[0] == ("texto1", "resp1")

def test_parse_csv_missing_column(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("entrada\ntexto1\n")
    try:
        parse_csv(str(path))
        assert False, "deveria lançar erro"
    except ValueError as e:
        assert "linha" in str(e).lower()
```

**Step 2/3/4: TDD** — implementar com `csv.DictReader`/`reader`; validar ≥2 colunas com mensagem citando número da linha; pular linhas em branco com registro.

**Commit:** `git commit -m "csv: parser de convenção fixa"`

### Task 15: Engine de lote

**Files:**
- Create: `src/prompt_wizard/evaluation.py`
- Test: `tests/test_evaluation.py`

**Step 1/2/3/4: TDD** — worker de lote: para cada linha, inferência pura no alvo + avaliação (métricas + LLM-judge) → EvaluationRow; falha isolada por linha → `failed`, demais progridem; calcula agregados (média, p90, contagem); SSE de progresso; stop manual.

**Commit:** `git commit -m "csv: engine de avaliação em lote"`

### Task 16: API Modo 2 + export

**Files:**
- Modify: `src/prompt_wizard/api.py`
- Test: `tests/test_api_evaluation.py`

**Step 1/2/3/4: TDD** — `POST /api/evaluations` (multipart), `GET /api/evaluations`, `GET /api/evaluations/{id}`, `GET /api/evaluations/{id}/rows`, `GET /api/evaluations/{id}/export` (CSV de resultados), `POST /api/evaluations/{id}/stop`, SSE `GET /api/evaluations/{id}/events`.

**Commit:** `git commit -m "api: avaliação CSV com export"`

---

## Fase 5 — CLI

### Task 17: Comandos do CLI

**Files:**
- Create: `src/prompt_wizard/cli.py`
- Test: `tests/test_cli.py`

**Step 1/2/3/4: TDD** — comandos Typer: `run` (inputs JSON + flags `--target-score`, `--max-iterations`, `--config`), `list`, `get`, `stop`, `evaluate <csv> --profile`. Usar `CliRunner` do Typer para testar; saída JSON espelhando API. O CLI usa os mesmos services/bancos (via `db.py`).

**Commit:** `git commit -m "cli: comandos run/list/get/stop/evaluate"`

### Task 18: Entry point

**Files:**
- Modify: `pyproject.toml`

**Step:** Adicionar script

```toml
[project.scripts]
prompt-wizard = "prompt_wizard.cli:app"
```

Run: `python -m prompt_wizard.cli --help`
Expected: lista comandos.

**Commit:** `git commit -m "cli: entry point instalável"`

---

## Fase 6 — SPA

### Task 19: Skeleton do frontend

**Files:**
- Create: `static/index.html`
- Create: `static/css/styles.css`
- Create: `static/js/main.js`
- Create: `static/js/api.js`
- Create: `static/js/sse.js`

**Step 1/2/3/4:** Montar SPA vanilla: página com abas "Gerar Prompt" e "Avaliar CSV"; API client com `fetch` para os endpoints; helper de SSE (`EventSource`); form para novo run, lista de runs, detalhe de run com iterações; upload de CSV com tabela de resultados e agregados; export de resultados via link. Sem build step; servir via FastAPI `StaticFiles`.

**Commit:** `git commit -m "spa: frontend vanilla js"`

### Task 20: Integração Frontend-Backend

**Files:**
- Modify: `src/prompt_wizard/main.py`

**Step:** Montar `StaticFiles` em `/` e `app_factory` chamando API + static. Verificar carregando `/`.

**Commit:** `git commit -m "spa: integração com fastapi static"`

---

## Fase 7 — Docs/empacotamento

### Task 21: README + .env.example

**Files:**
- Create: `README.md`
- Create: `.env.example`

**Step 1/2/3/4:** Documentar: instalação, config (perfis, run_defaults), env keys (OPENAI_API_KEY, etc.), uso CLI e SPA, contratos principais. `.env.example` com variáveis placeholder.

**Commit:** `git commit -m "docs: readme e env example"`

---

## Verificação Final

Run: `pytest -v`
Run: `python -m prompt_wizard.cli --help`
Run: `uvicorn prompt_wizard.main:app --reload` (smoke local)

Todos devem passar. Após isso, sinalizar conclusão e oferecer `finishing-a-development-branch`.