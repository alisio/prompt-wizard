# Prompt Wizard — Design

Data: 2026-08-11
Status: Aprovado

## Objetivo

Ferramenta que gera automaticamente um prompt de LLM a partir de uma saída desejada e um contexto de entrada, com endpoints compatíveis com OpenAI. Duas modalidades:

1. **Gerar prompt** — ciclo iterativo com orquestrador, implementador e revisor.
2. **Avaliar modelo via CSV** — executa cada linha de um CSV (texto de entrada) no modelo alvo e avalia qualitativa e quantitativamente contra a resposta esperada.

## Fluxo — Modo 1 (Gerar prompt)

```
POST /api/runs {saída desejada, contexto, overrides}
        |
        v
Engine de orquestração (async background task)
        |
        |  orquestrador -> implementador -> (prompt vN)
        v
Runner: executa prompt + contexto no MODELO ALVO
        |
        v
Revisor: saída real vs. golden (score 0-100 + feedback)
        |
        |  score >= meta OU n == max?
        v
  sim -> FIM (melhor prompt) ; não -> feedback p/ implementador (nova iteração)
```

- Cada agente usa um **perfil do config YAML** (provider + modelo + params).
- Cada iteração persiste `prompt`, `actual_output`, `score`, `feedback`.
- Progresso via **SSE** em `/api/runs/{id}/events`.

## Fluxo — Modo 2 (Avaliar via CSV)

- CSV com convenção fixa: **1ª coluna = entrada, 2ª = resposta esperada**; delimitador vírgula; cabeçalho.
- Cada linha tem o conteúdo da coluna de entrada enviado **integralmente** para inferência no modelo alvo (mensagem pura, sem template).
- Avaliação reutiliza o **mesmo motor** do revisor (Modo 1): similaridade textual determinística + LLM-judge (0–100) + feedback.
- `Evaluation` pode referenciar `run_id` opcional (auditoria) e **não reaplica** o prompt gerado.
- Agregados por lote: média, p90, contagem.

## Arquitetura

| Camada | Componente | Detalhes |
|---|---|---|
| Frontend | SPA vanilla JS (ES modules) | `static/` servido pelo FastAPI, sem build |
| API | FastAPI | REST + SSE |
| Engine | `orchestrator` | State machine do ciclo iterativo (Modo 1) |
| Agentes | implementador + revisor | Invocados via `litellm` |
| Runner | execução no modelo alvo | `litellm` com contexto de entrada |
| Métricas | `metrics.py` | Levenshtein, cosseno embeddings, ROUGE-L, LLM-judge |
| Persistência | SQLite + SQLModel | Run, Iteration, Event, Evaluation, EvaluationRow |
| CLI | Typer | `run/list/get/stop/evaluate` |

## Modelo de dados

- **Run**: id, status (`pending/running/completed/failed/stopped`), `desired_output`, `context_input`, `target_profile`, `max_iterations`, `target_score`, snapshot config, timestamps.
- **Iteration**: run_id, número, `prompt`, `actual_output`, `score`, `feedback`, status, erro.
- **Event**: run_id (ou evaluation_id), tipo, payload, ordem.
- **Evaluation**: id, run_id (opcional), status, caminho CSV, profile alvo, agregados, timestamps.
- **EvaluationRow**: evaluation_id, nº linha, input, expected, response, métricas por linha, feedback, status.

## Critério de parada

```
para quando: score >= run.target_score  OR  iteracao >= run.max_iterations
melhor prompt: max(score); desempate: iteração mais recente
```

Defaults do config: `target_score: 85`, `max_iterations: 5`. Sobrescrevíveis por run (API/CLI/SPA). Validados: `target_score` ∈ [0,100]; `max_iterations` ≥ 1.

## Parametrização (3 camadas)

1. **config.yaml** → `run_defaults: {target_score, max_iterations}`.
2. **Por run** → campos opcionais no payload da requisição (API/SPA/CLI).
3. **Snapshot** → cada Run grava os valores efetivos na criação.

## Tratamento de erros

- Erro de provider (timeout/rate limit/chave inválida): até 3 retries com backoff; persistindo → iteração `failed` → run `failed`.
- Saída inválida do implementador (empty/parse): 1 retry; persistindo → iteração `failed`.
- Stop manual: flag consultada entre iterações; run `stopped` com último melhor prompt.
- Modo 2: falha em uma linha não aborta o lote (linha `failed`, demais progridem). CSV malformado → erro claro com nº da linha, nenhuma inferência iniciada.
- Nenhuma chave transita UI/CLI/banco; tudo em env vars.

## Testes

- **Unit**: parsers, normalização de score, state machine, SSE notifier, CLI.
- **Integration**: `httpx.MockTransport` simulando providers; cenários: convergência, última iteração, não-convergência, erro de provider, saída inválida, stop manual.

## Stack

Python 3.11+, FastAPI, `litellm`, SQLModel, SQLite, Typer, pytest, httpx (MockTransport), SPA vanilla ES modules.