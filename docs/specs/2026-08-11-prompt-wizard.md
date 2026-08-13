# Spec: Prompt Wizard

Date: 2026-08-11
Status: Aprovado

## Context

Design aprovado em `docs/plans/2026-08-11-prompt-wizard-design.md`. Ferramenta com duas modalidades: (1) gerar automaticamente um prompt via ciclo iterativo orquestrado; (2) avaliar um modelo em lote a partir de um CSV, comparando respostas esperadas e reais qualitativa e quantitativamente.

## Actors

- **Usuário** — opera via SPA ou CLI.
- **Orquestrador** — coordena o ciclo e decide a parada (Modo 1).
- **Implementador** — propõe prompt candidato a partir do contexto + feedback (Modo 1).
- **Revisor** — compara saída real vs. desejada; emite score 0–100 + feedback (Modo 1 e Modo 2).
- **Modelo alvo** — executa prompt/entrada no provider configurado.
- **Engine de avaliação CSV** — orquestra o lote (Modo 2).

## Preconditions

- Backend com `config.yaml` carregado, com perfis de agente válidos (provider/modelo por agente).
- Chaves de API disponíveis via variáveis de ambiente (nunca via UI/CLI/banco).
- Modo 1: usuário informa saída desejada (exemplo/Golden) e contexto de entrada único.
- Modo 2: CSV no formato fixo (1ª col = entrada, 2ª = resposta esperada; delimitador vírgula; cabeçalho).
- Modelo alvo acessível e com credentials disponíveis.

## Scenarios

### Modo 1 — Gerar prompt

**1. Happy path**

```
Given uma saída desejada e um contexto de entrada válidos
When o usuário inicia um run
Then o orquestrador aciona o implementador
And a cada iteração: prompt gerado é executado no modelo alvo com o contexto
And o revisor compara a saída real com a desejada emitindo score (0-100) e feedback
When score de uma iteração >= target_score
Then run finaliza completed e retorna o melhor prompt + score + feedback
```

**2. Convergência na última iteração**

```
Given um run com max_iterations = 3
When o score de convergência é atingido exatamente na iteração 3
Then run finaliza completed sem iteração extra
```

**3. Não convergência**

```
Given max_iterations:{n} e nenhum score alcança target_score
When a iteração {n} completa
Then run finaliza completed retornando o prompt de maior score
And desempate: iteração mais recente
```

**4. Erro de provider no modelo alvo**

```
Given o modelo alvo retorna timeout/rate limit/chave inválida
When a falha ocorre
Then o engine tenta até 3 retries com backoff
And se persistir, a iteração falha e o run finaliza failed
```

**5. Saída inválida do implementador**

```
Given o implementador retorna prompt vazio ou não-parseável
Then o engine faz 1 retry
And se persistir, iteração failed
And o run continua se houver iteração válida anterior, senão finaliza failed
```

**6. Stop manual**

```
Given um run em andamento
When o usuário solicita parada
Then o engine pausa entre iterações
And run finaliza stopped preservando o último melhor prompt
```

**7. Agentes com providers distintos**

```
Given perfis de agente com providers/modelos diferentes
When o run executa
Then cada agente usa seu próprio perfil de configuração
```

### Modo 2 — Avaliar modelo via CSV

**8. Happy path padrão**

```
Given um CSV válido (1ª col entrada, 2ª resposta esperada)
When o usuário inicia uma evaluation com um profile alvo
Then cada linha é enviada integralmente (entrada pura) ao modelo
And o motor de avaliação calcula métricas determinísticas (similaridade) + score LLM-judge + feedback
And agregados são calculados (média, p90, contagem)
And os resultados podem ser exportados
```

**9. JSON/colunas extras**

```
Given um CSV com colunas adicionais além das duas primeiras
When a evaluation roda
Then apenas as 2 primeiras colunas são usadas
And linhas em branco são puladas e registradas
```

**10. CSV malformado**

```
Given um CSV sem pelo menos 2 colunas em alguma linha
When a evaluation é iniciada
Then retorna erro claro indicando o número da linha problemática
And nenhuma inferência é iniciada
```

**11. Falha por linha**

```
Given uma linha que causa erro de provider
When o lote está rodando
Then apenas a linha afetada marca failed
And as demais linhas progridem normalmente
```

**12. Lote integrado**

```
Given um evaluation com run_id de origem (opcional)
When a evaluation referencia um run do Modo 1
Then serve apenas para auditoria/contexto (não reaplica o prompt gerado)
```

## Acceptance Criteria

- [ ] Run sempre devolve prompt final + score (0–100) + feedback do revisor.
- [ ] Número de iterações nunca excede `max_iterations` (default 5); pára ao atingir `target_score` (default 85) sem iteração extra.
- [ ] Cada iteração persiste status e dispara evento SSE em ordem.
- [ ] `target_score` ∈ [0,100] e `max_iterations` ≥ 1; valores inválidos retornam 422.
- [ ] CLI (`run/list/get/stop` e `evaluate`) espelha a API com saída JSON equivalente.
- [ ] SPA: criar run, listar runs, detalhar iterações (prompt, saída real, score, feedback), parar; aba Avaliar CSV (upload, tabela por linha, agregados, exportar).
- [ ] Nenhuma chave de API exibida/armazenada fora do ambiente.
- [ ] Runs e evaluations persistem após restart (SQLite).
- [ ] Apenas uma execução de inferência em andamento por run/evaluation (sem corrida).
- [ ] Modo 2: cada linha válida tem score LLM-judge + ≥1 métrica determinística; agregados = média/p90/contagem; falha isolada por linha não aborta o lote.

## Out of Scope

- Multi-contexto por run.
- Benchmark comparativo entre múltiplos runs.
- Placeholder `{{input}}` reaplicando prompt gerado no CSV.
- Autenticação/multiusuário.
- Versionamento/rollback de prompts em banco.
- Otimização de custo/latência.
- Framework/build step no frontend.
- Integração com providers não compatíveis com OpenAI/`litellm`.