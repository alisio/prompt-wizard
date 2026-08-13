# Prompt Wizard — Arquitetura

## Visão geral

```
┌──────────────┐     ┌──────────────────────────────────────┐
│   CLI/Typer  │────▶│              FastAPI                  │
│  (wizard,    │     │  (create_app + 13 endpoints /api)     │
│   wizard-eval│     │         + SPA (index.html)            │
│   wizard-serve)    │         + StaticFiles                 │
└──────────────┘     └────────────┬─────────────────────────┘
                                  │
                                  ▼
┌───────────────────────────────────────────────────────────┐
│                       Engine                               │
│  ┌──────────────┐  ┌──────────┐  ┌────────────────────┐   │
│  │   Runner      │  │  Batch   │  │  Orchestrator      │   │
│  │ run_prompt_   │  │ run_     │  │ validate_transition│   │
│  │ wizard()      │  │ eval()   │  │ should_stop()      │   │
│  └──────┬───────┘  └────┬─────┘  └────────────────────┘   │
│         │               │                                  │
│         ▼               ▼                                  │
│  ┌────────────────────────────────────────┐                │
│  │  Agents                                │                │
│  │  implementar_prompt / coletar_scores   │                │
│  │  _best_iteration (mediana, tie-break)  │                │
│  └────────────────────────────────────────┘                │
└──────────────┬────────────────────────────────────────────┘
               │
     ┌─────────┼─────────┬──────────────┐
     ▼         ▼         ▼              ▼
  LLMClient Repository  Notifier    Embedder
  (Protocol)  (Protocol) (Protocol)  (Protocol)
     │          │          │             │
     ▼          ▼          ▼             ▼
  HttpxLLM  SqliteRepo  NoopNotifier  Deterministic
  Client     (SQLModel)   _PollNotifier Embedder
                                HttpxEmbedder
```

A aplicação segue uma arquitetura hexagonal leve: o **engine** (núcleo) depende
de **Protocols** (seams) para LLM, persistência, notificações e embeddings.
Isoladamente, cada seam pode ser trocado sem reescrever o núcleo.

---

## Seams (Protocols)

Projetados como `typing.Protocol` com `@runtime_checkable` para testabilidade
e extensibilidade.

### `LLMClient`

```python
class LLMClient(Protocol):
    def complete(self, profile: str, messages: list[Message]) -> str: ...
```

**Implementação padrão:** `HttpxLLMClient` — chama `POST /v1/chat/completions`
com retry exponencial (3 tentativas, backoff 1s base), sem retry em 4xx.

**Uso no engine:** implementer gera prompts, reviewer coleta scores,
target executa prompts candidatos.

### `Repository`

```python
class Repository(Protocol):
    def add_run(self, run: Run) -> Run: ...
    def get_run(self, run_id: int) -> Run | None: ...
    def list_runs(self) -> list[Run]: ...
    def update_run_status(self, run_id: int, status: Status) -> Run | None: ...
    def update_run_best(self, run_id: int, best_prompt: str, best_score: float) -> Run | None: ...
    def add_iteration(self, iteration: Iteration) -> Iteration: ...
    def update_iteration(self, iteration_id: int, ...) -> Iteration | None: ...
    def list_iterations(self, run_id: int) -> list[Iteration]: ...
    def add_evaluation(self, evaluation: Evaluation) -> Evaluation: ...
    def get_evaluation(self, evaluation_id: int) -> Evaluation | None: ...
    def list_evaluations(self) -> list[Evaluation]: ...
    def update_evaluation_status(self, evaluation_id: int, status: Status) -> Evaluation | None: ...
    def update_evaluation_aggregates(self, evaluation_id: int, ...) -> Evaluation | None: ...
    def update_evaluation_progress(self, evaluation_id: int, ...) -> Evaluation | None: ...
    def add_row(self, row: EvaluationRow) -> EvaluationRow: ...
    def list_rows(self, evaluation_id: int) -> list[EvaluationRow]: ...
    def save_snapshot(self, snapshot: Snapshot) -> Snapshot: ...
```

**Implementação padrão:** `SqliteRepository` — SQLModel sync com SQLAlchemy
`create_engine`. Tabelas: `run`, `iteration`, `evaluation`, `evaluation_row`,
`snapshot`.

### `Notifier`

```python
class Notifier(Protocol):
    def notify(self, run_id: int, event: str, payload: dict[str, Any] | None = None) -> None: ...
```

**Implementações:**
- `NoopNotifier` — apenas loga (usado pela API).
- `_PollNotifier` — imprime `.` no stderr (usado pelo CLI com `--poll`).

### `Embedder`

```python
class Embedder(Protocol):
    def embed(self, text: str) -> list[float]: ...
```

**Implementações:**
- `DeterministicEmbedder` — bag-of-chars hash, dimensão 128, determinístico.
- `HttpxEmbedder` — chama `POST /v1/embeddings` (OpenAI-compatível).

---

## Modelo de execução

### Síncrono com background threads (API)

- Endpoints **criam** runs/evaluations de forma síncrona (retorno imediato).
- `POST /.../start` dispara uma **`threading.Thread(daemon=True)`** que executa
  o engine em background. Locks (`threading.Lock`) impedem double-start.
- O frontend faz **polling a cada 1.5s** via `GET /api/runs/{id}` ou
  `GET /api/evaluations/{id}` (sem SSE/EventSource).

### Runner síncrono (CLI)

- `run_prompt_wizard()` executa o ciclo implementador→revisor em foreground.
- `run_evaluation()` processa o CSV inteiro em foreground.

### Máquina de estados

```
PENDING ──▶ RUNNING ──▶ COMPLETED
                │
                ├──▶ FAILED
                └──▶ STOPPED
```

Transições inválidas (ex.: COMPLETED→RUNNING) são rejeitadas por
`validate_transition()`.

Nota: `STOPPED→RUNNING` (resume) e `RUNNING→RUNNING` (re-entrada, idempotente) também são transições válidas; ver `orchestrator.TRANSITIONS`.

---

## Decisões de stack enxuta

O Prompt Wizard mantém dependências mínimas intencionalmente. Abaixo, cada
decisão de projeto e o gatilho que justificaria reintroduzir a dependência
removida.

| Decisão | Justificativa | Gatilho para reintroduzir |
|---|---|---|
| **httpx direto** (sem litellm) | Apenas 1 provider OpenAI-compatível. litellm adiciona 20+ deps e complexidade de configuração. | Adicionar 2º provider não-OpenAI-compat → criar adapter LLMClient que use litellm internamente. |
| **Polling 1.5s** (sem SSE) | Latência aceitável para runs de 5–30s, implementação mais simples e sem dep de `sse-starlette`. | Latência percebida > 3s em runs longos → implementar `SseNotifier` + `sse-starlette`. |
| **SQLite sync** (sem aiosqlite) | CSV batch < 100 linhas típico, sem concorrência real no engine. SQLModel sync é mais simples. | Lote CSV > 1000 linhas → Repository assíncrono (`aiosqlite`) + `AsyncRepository` protocol. |
| **DeterministicEmbedder** (sem API de embedding) | Similaridade cosseno puramente sintática é suficiente para o MVP. Zero latência de rede. | Similaridade semântica necessária → configurar `HttpxEmbedder` com modelo de embedding real. |
| **Sem SSE / EventSource** | Polling 1.5s simplifica deployment (sem conexão permanente) e evita dep `sse-starlette`. | Ver "Polling 1.5s" acima. |
| **Threading.Thread** (sem Celery / arq) | Apenas 1 run concorrente por processo, sem fila. Thread daemon = sem limpeza. | Múltiplos runs simultâneos ou execução > 5 min → fila de tarefas (Redis + arq) ou Celery. |
| **`run:` chave YAML** (não `run_defaults`) | Mais sucinto no YAML — o nome `run` é semanticamente claro como seção de defaults. | — |
| **`tie_break` top-level** | Afeta lógica do engine, não apenas defaults do run. | — |

---

## Estrutura de módulos

```
src/prompt_wizard/
├── __init__.py          # Versão (0.1.0)
├── cli.py               # Typer CLI (3 comandos: wizard, wizard-eval, wizard-serve)
├── api.py               # FastAPI app factory (create_app) + 13 endpoints + index.html
├── config.py            # AppConfig, load_config, apply_overrides
├── models.py            # SQLModel: Run, Iteration, Evaluation, EvaluationRow, Snapshot, Status
├── metrics.py           # levenshtein, levenshtein_ratio, rouge_l, cosine_similarity, score_ponderado
├── embedder.py          # Embedder Protocol + DeterministicEmbedder + HttpxEmbedder
├── llm_client.py        # LLMClient Protocol + HttpxLLMClient
├── repository.py        # Repository Protocol + SqliteRepository
├── notifier.py          # Notifier Protocol + NoopNotifier
├── parsers.py           # parse_implementer_output, parse_reviewer_output, read_expected_csv, export_csv/json
├── engine/
│   ├── __init__.py
│   ├── orchestrator.py  # validate_transition, should_stop
│   ├── agents.py        # implementar_prompt, coletar_scores, _best_iteration
│   ├── runner.py        # run_prompt_wizard
│   └── batch.py         # run_evaluation
└── static/
    ├── index.html       # SPA (WCAG 2.1 AA)
    ├── app.js           # Lógica da UI (ES module)
    ├── utils.js         # api(), poll(), escapeHtml(), formatScore()
    ├── utils.test.mjs   # Testes JS (Node.js)
    └── style.css        # Mobile-first, prefers-reduced-motion
```

---

## Como contribuir

1. **Protocols primeiro** — ao adicionar uma nova dependência externa, crie um
   `Protocol` no módulo correspondente e implemente o adapter separadamente.
2. **Testes junto com código** — pytest para Python, `node --test` para JS.
3. **Configuração tipada** — novos parâmetros de config vão nos dataclasses de
   `config.py` (ProviderConfig, ReviewerConfig, etc.) com fallback sensível.
4. **Mantenha as seams** — se precisar de um novo provider (ex.: Anthropic),
   crie um `AnthropicLLMClient` que implemente `LLMClient`, não modifique o
   engine.
5. **Leia o [README](../README.md)** para instruções de instalação, uso e testes.

---

## Planos de referência

O plano canônico de referência para a arquitetura atual é o **plano consolidado**
(armazenado em vault externo). Os planos anteriores em `docs/plans/` estão
**superseded** e mantidos apenas para consulta histórica.