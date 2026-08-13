# Prompt Wizard

**Iterative prompt refinement engine** — otimiza prompts de sistema automaticamente
através de um ciclo implementador→revisor com múltiplas amostras, e avalia
modelos LLM contra datasets CSV.

> **Stack:** FastAPI + SQLModel (sync) + httpx + Typer  
> **Frontend:** SPA vanilla JS (sem frameworks, sem SSE)

---

## Instalação

**Requisito:** Python 3.11+

```bash
# Criar e ativar ambiente virtual
python -m venv .venv
source .venv/bin/activate

# Instalar o pacote (modo editável com dependências de desenvolvimento)
pip install -e ".[dev]"
```

### Variáveis de ambiente

| Variável | Obrigatória | Padrão | Descrição |
|---|---|---|---|
| `OPENAI_API_KEY` | Sim (se usar OpenAI) | — | Chave da API |
| `OPENAI_BASE_URL` | Não | `https://api.openai.com/v1` | URL base compatível com OpenAI |

---

## Configuração

O Prompt Wizard carrega configuração em 3 camadas:

1. **YAML base** — arquivo `config.yaml` no diretório atual (ou caminho customizado com `--config`)
2. **Run overrides** — parâmetros passados via CLI ou API (`--target-score`, `--max-iterations`)
3. **Snapshot** — configuração congelada no momento da criação do run

Se nenhum `config.yaml` for encontrado, o bundled `config.example.yaml` é usado como fallback.

### Estrutura do YAML

```yaml
provider:
  max_retries: 3           # Retentativas por chamada LLM

reviewer:
  samples: 3               # Amostras de scoring por iteração
  temperature: 0.0
  max_retries_per_sample: 2

implementer:
  max_retries: 1           # Retentativas para geração de prompt

run:
  target_score: 85         # Score (0–100) que interrompe iterações
  max_iterations: 5        # Máximo de iterações por run
  max_failed_iterations: 5 # Máx. falhas consecutivas antes de abortar

tie_break: "oldest"        # "oldest" ou "newest" — desempate de scores
```

Consulte `config.example.yaml` para um exemplo completo.

---

## Modalidades de uso

### 1. Gerar prompt otimizado (`prompt-wizard wizard`)

O ciclo:

1. **Implementer** — gera um prompt candidato baseado na descrição do output desejado
2. **Target LLM** — executa o prompt candidato para produzir output real
3. **Reviewer** — coleta N amostras de score (default 3), calcula a **mediana**, consolida feedback
4. Repete até atingir `target_score` ou `max_iterations`
5. Seleciona o melhor prompt (maior score; desempate conforme `tie_break`)

```bash
prompt-wizard wizard \
  --desired-output "Responda em português de forma clara e amigável" \
  --context-input "Chatbot de suporte ao cliente" \
  --target-score 90 \
  --max-iterations 10 \
  --model gpt-4o \
  --poll
```

**Flags principais:**

| Flag | Atalho | Descrição |
|---|---|---|
| `--desired-output` | `-d` | (obrigatório) Descrição do output desejado |
| `--context-input` | `-c` | Descrição opcional de contexto/usuario |
| `--target-score` | `-s` | Score alvo (0–100) que interrompe o ciclo |
| `--max-iterations` | `-i` | Máximo de iterações |
| `--model` | `-m` | Modelo LLM (implementer + reviewer) |
| `--profile` | `-p` | Perfil do modelo alvo para o run |
| `--config` | `-f` | Caminho do arquivo de configuração |
| `--db` | | Caminho do banco SQLite |
| `--poll` | | Mostra indicador de progresso no terminal |

### 2. Avaliar modelo via CSV (`prompt-wizard wizard-eval`)

Processa cada linha do CSV enviando o input ao LLM, comparando a resposta com o
expected usando 3 métricas, e exibe agregados.

```bash
prompt-wizard wizard-eval \
  --csv dados.csv \
  --message-template "Traduza para inglês: {input}" \
  --model gpt-4o
```

**Formato CSV:** primeira coluna = input, segunda coluna = expected (sem cabeçalho).

**Métricas por linha:**

| Métrica | Descrição | Faixa |
|---|---|---|
| **Levenshtein ratio** | Distância de edição normalizada | 0.0 – 1.0 |
| **Cosine similarity** | Similaridade entre embeddings (bag-of-chars hash) | 0.0 – 1.0 |
| **ROUGE-L F-measure** | LCS entre referência e candidato | 0.0 – 1.0 |
| **Score ponderado** | `0.3×levenshtein + 0.3×cosine + 0.4×rouge_l`, escalado para 0–100 | 0 – 100 |

**Agregados:** média (avg), mediana (P50), percentil 90 (P90).

---

## SPA / Web UI

```bash
prompt-wizard wizard-serve --port 8000
```

Acesse http://127.0.0.1:8000. A interface possui duas abas:

- **Runs** — cria, inicia e acompanha runs de refinamento de prompt
- **Evaluations** — cria, inicia e acompanha avaliações CSV

O frontend faz **polling a cada 1.5s** (sem SSE/EventSource). Background threads
executam runs de forma assíncrona.

---

## Endpoints da API

Todos os endpoints servidos em `/api` (sem prefixo `/v1`).

### Runs

| Método | Rota | Descrição |
|---|---|---|
| `POST` | `/api/runs` | Criar run |
| `GET` | `/api/runs` | Listar runs |
| `GET` | `/api/runs/{id}` | Obter run |
| `POST` | `/api/runs/{id}/start` | Iniciar run (background) |
| `POST` | `/api/runs/{id}/stop` | Parar run |
| `GET` | `/api/runs/{id}/iterations` | Listar iterações do run |

### Evaluations

| Método | Rota | Descrição |
|---|---|---|
| `POST` | `/api/evaluations` | Criar evaluation |
| `GET` | `/api/evaluations` | Listar evaluations |
| `GET` | `/api/evaluations/{id}` | Obter evaluation |
| `POST` | `/api/evaluations/{id}/start` | Iniciar evaluation (background) |
| `POST` | `/api/evaluations/{id}/stop` | Parar evaluation |
| `GET` | `/api/evaluations/{id}/rows` | Listar linhas da evaluation |
| `GET` | `/api/evaluations/{id}/export?format=csv\|json` | Exportar resultados |

---

## Testes

```bash
# Python (pytest)
pytest tests/ -q

# JavaScript (Node.js)
node --test src/prompt_wizard/static/utils.test.mjs

# Linter
ruff check src/prompt_wizard/ tests/

# Type checking
mypy --strict src/prompt_wizard/ tests/
```

---

## Limitações / Notas

- **Scores não são comparáveis entre domínios.** Um score 85 num domínio
  não equivale a 85 noutro. Calibre com um golden set por domínio.
- **`max_failed_iterations`** padrão = valor de `max_iterations`.
- **`message_template`** padrão = `"{input}"` (substitui o placeholder pelo
  conteúdo da primeira coluna do CSV).
- O **embedder** padrão é determinístico (bag-of-chars hash) — a similaridade
  cosseno é puramente sintática. Para similaridade semântica, troque por
  `HttpxEmbedder` ou outro embedder real (veja `docs/architecture.md`).

---

## Exemplo de `config.yaml`

```yaml
provider:
  max_retries: 3

reviewer:
  samples: 3
  temperature: 0.0
  max_retries_per_sample: 2

implementer:
  max_retries: 1

run:
  target_score: 85
  max_iterations: 5
  max_failed_iterations: 5

tie_break: "oldest"
```

---

Para detalhes de arquitetura, seams e decisões de stack, consulte
[`docs/architecture.md`](docs/architecture.md).