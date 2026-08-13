# Frontend UX & Acessibilidade Implementation Plan

> **Para Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans para implementar este plano tarefa a tarefa.

**Data:** 2026-08-11
**Status:** Aprovado

**Goal:** Elevar a SPA vanilla do Prompt Wizard aos critérios de UI/UX e acessibilidade do skill `ui-ux-pro-web` (WCAG 2.1 AA): foco visível, navegação por teclado, alvo de toque ≥44px, ARIA em tabs/listas/live regions, estados de loading/erro, responsivo em mobile e microcopy consistente em pt-BR.

**Architecture:** Extrai helpers puros (escape, status, truncate) para `static/utils.js` testável via `node:test`, mantendo `app.js` como cola de DOM. Nenhuma mudança no backend (`main.py` continua servindo `static/` via `StaticFiles`). Suites separadas: `pytest` (regressão das estáticas) e `npm test` (unit dos helpers JS).

**Tech Stack:** HTML5 semântico, CSS puro com design tokens, JavaScript ESM vanilla (sem build step), Node 22 (`node:test`), pytest/FastAPI TestClient.

---

## Arquivos afetados

| Ação | Caminho |
|---|---|
| Modify | `src/prompt_wizard/static/index.html` |
| Modify | `src/prompt_wizard/static/app.js` |
| Modify | `src/prompt_wizard/static/style.css` |
| Modify | `tests/test_static.py` |
| Create | `src/prompt_wizard/static/utils.js` |
| Create | `package.json` (raiz) |
| Create | `tests/static/utils.test.js` |

---

### Task 1: Base de acessibilidade no `index.html`

**Files:**
- Modify: `src/prompt_wizard/static/index.html`

**Step 1:** Substituir o arquivo inteiro por esta versão final (skip link, `main` focalizável, região de erro `role="alert"`, tabs com ARIA, panels com `role="tabpanel"`, `aria-live` em status, wrappers `.table-scroll`, tabelas com `aria-label`, tudo o resto preservado):

```html
<!DOCTYPE html>
<html lang="pt-BR">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Prompt Wizard</title>
  <link rel="stylesheet" href="/static/style.css" />
</head>
<body>
  <a class="skip-link" href="#main">Pular para o conteúdo</a>

  <header>
    <h1>Prompt Wizard</h1>
    <nav aria-label="Seções">
      <div role="tablist" aria-label="Seções" class="tabs">
        <button id="tab-gerar" class="tab active" role="tab" aria-selected="true" aria-controls="view-gerar" data-tab="gerar">Gerar Prompt</button>
        <button id="tab-avaliar" class="tab" role="tab" aria-selected="false" aria-controls="view-avaliar" data-tab="avaliar">Avaliar CSV</button>
      </div>
    </nav>
  </header>

  <main id="main" tabindex="-1">
    <div id="error-msg" role="alert" class="error" hidden></div>

    <section id="view-gerar" class="view active" role="tabpanel" aria-labelledby="tab-gerar">
      <form id="form-gerar">
        <label>Saída desejada
          <textarea id="desired-output" rows="4" required></textarea>
        </label>
        <label>Contexto de entrada
          <textarea id="context-input" rows="4"></textarea>
        </label>
        <div class="row">
          <label>Perfil alvo
            <input id="profile-name" type="text" placeholder="target" />
          </label>
          <label>Score alvo
            <input id="target-score" type="number" min="0" max="100" placeholder="85" />
          </label>
          <label>Máx. iterações
            <input id="max-iterations" type="number" min="1" placeholder="5" />
          </label>
        </div>
        <button type="submit">Criar run</button>
      </form>

      <div id="runs-list" aria-live="polite"></div>

      <div id="run-detail" hidden>
        <h2>Run <span id="detail-id"></span></h2>
        <p id="detail-status-wrap" aria-live="polite">Status: <strong id="detail-status"></strong></p>
        <p>Melhor score: <span id="detail-score"></span></p>
        <button id="btn-start" hidden>Iniciar</button>
        <button id="btn-stop" hidden>Parar</button>
        <pre id="detail-prompt"></pre>
        <div class="table-scroll">
          <table id="detail-iterations" aria-label="Iterações do run"></table>
        </div>
      </div>
    </section>

    <section id="view-avaliar" class="view" role="tabpanel" aria-labelledby="tab-avaliar">
      <form id="form-avaliar">
        <label>Arquivo CSV (1ª col. entrada, 2ª col. esperado)
          <input id="csv-file" type="file" accept=".csv" required />
        </label>
        <label>Perfil alvo
          <input id="eval-profile" type="text" placeholder="target" />
        </label>
        <button type="submit">Enviar avaliação</button>
      </form>

      <div id="evals-list" aria-live="polite"></div>

      <div id="eval-detail" hidden>
        <h2>Avaliação <span id="eval-detail-id"></span></h2>
        <p id="eval-status-wrap" aria-live="polite">Status: <strong id="eval-detail-status"></strong></p>
        <p>Média: <span id="eval-avg"></span> · p90: <span id="eval-p90"></span></p>
        <button id="eval-btn-start" hidden>Iniciar</button>
        <a id="eval-btn-export" hidden href="#">Exportar CSV</a>
        <div class="table-scroll">
          <table id="eval-rows" aria-label="Resultados por linha"></table>
        </div>
      </div>
    </section>
  </main>

  <script type="module" src="/static/app.js"></script>
</body>
</html>
```

**Step 2:** Verificação — carregar `/` com `uvicorn prompt_wizard.main:create_app --factory` e conferir: sem JS, o skip link existe, `main` tem `id="main"`, tabs têm `aria-selected`, painéis têm `role="tabpanel"`, `role="tablist"` está em `<div>` (não em `<nav>`).

**Step 3:** Commit

```bash
git add src/prompt_wizard/static/index.html
git commit -m "spa: base de acessibilidade no index (skip link, ARIA tabs, aria-live)"
```

---

### Task 2: Helpers puros + testes Node

**Files:**
- Create: `src/prompt_wizard/static/utils.js`
- Create: `package.json`
- Create: `tests/static/utils.test.js`

**Step 1: Escrever os testes (ele vão falhar — utils.js ainda não existe)**

Criar `tests/static/utils.test.js`:

```js
import { test } from "node:test";
import assert from "node:assert/strict";

import { esc, statusClass, statusLabel, truncate, poll } from "../../src/prompt_wizard/static/utils.js";

test("esc escapa caracteres HTML", () => {
  assert.equal(esc(`<b>"a" & 'b'</b>`), "&lt;b&gt;&quot;a&quot; &amp; &#39;b&#39;&lt;/b&gt;");
});

test("esc lida com null/undefined", () => {
  assert.equal(esc(null), "");
  assert.equal(esc(undefined), "");
});

test("statusClass mapeia status", () => {
  assert.equal(statusClass("completed"), "status-ok");
  assert.equal(statusClass("running"), "status-run");
  assert.equal(statusClass("pending"), "status-warn");
  assert.equal(statusClass("stopped"), "status-warn");
  assert.equal(statusClass("failed"), "status-err");
  assert.equal(statusClass(undefined), "status-err");
  assert.equal(statusClass("COMPLETED"), "status-ok");
});

test("statusLabel localiza para pt-BR", () => {
  assert.equal(statusLabel("running"), "Em execução");
  assert.equal(statusLabel("completed"), "Concluído");
  assert.equal(statusLabel("pending"), "Pendente");
  assert.equal(statusLabel("stopped"), "Parado");
  assert.equal(statusLabel("failed"), "Falhou");
  assert.equal(statusLabel("desconhecido"), "desconhecido");
});

test("truncate corta com reticências", () => {
  assert.equal(truncate("abc", 5), "abc");
  assert.equal(truncate("abcdef", 5), "abcde…");
  assert.equal(truncate(null, 5), "");
});

test("poll para quando onStop retorna true", async () => {
  const received = [];
  let n = 0;
  const cancel = poll(
    async () => ({ status: ++n === 1 ? "running" : "completed" }),
    (d) => received.push(d),
    (d) => d.status === "completed",
    10
  );
  await new Promise((r) => setTimeout(r, 35));
  cancel();
  assert.ok(received.length >= 2, "deve receber ao menos 2 amostras");
  assert.equal(received.at(-1).status, "completed");
});

test("poll cancel impede novas chamadas", async () => {
  let n = 0;
  const cancel = poll(async () => ++n, () => {}, () => false, 10);
  await new Promise((r) => setTimeout(r, 25));
  const count = n;
  cancel();
  await new Promise((r) => setTimeout(r, 30));
  assert.equal(n, count, "nenhuma chamada após cancel");
});
```

Criar `package.json` na raiz:

```json
{
  "name": "prompt-wizard-static",
  "private": true,
  "type": "module",
  "scripts": {
    "test": "node --test tests/static/*.test.js"
  }
}
```

**Step 2: Rodar para ver falhar**

Run: `npm test`
Expected: FAIL — `ERR_MODULE_NOT_FOUND` / cannot find `utils.js`.

**Step 3: Implementar o helper**

Criar `src/prompt_wizard/static/utils.js`:

```js
export const STATUS_LABELS = {
  pending: "Pendente",
  running: "Em execução",
  completed: "Concluído",
  failed: "Falhou",
  stopped: "Parado",
};

/**
 * Localiza um status de run/avaliação para pt-BR.
 * @param {string} [status] - Status cru retornado pela API.
 * @returns {string} Rótulo em pt-BR (ou o próprio status se desconhecido).
 */
export function statusLabel(status) {
  return STATUS_LABELS[String(status ?? "").toLowerCase()] ?? String(status ?? "");
}

/**
 * Mapeia status para classe CSS de cor semântica.
 * @param {string} [status] - Status cru.
 * @returns {"status-ok"|"status-run"|"status-warn"|"status-err"} Classe CSS.
 */
export function statusClass(status) {
  const s = String(status ?? "").toLowerCase();
  if (s === "completed") return "status-ok";
  if (s === "running") return "status-run";
  if (s === "pending" || s === "stopped") return "status-warn";
  return "status-err";
}

/**
 * Escapa caracteres HTML perigosos (& < > " ').
 * @param {unknown} text - Valor qualquer; null/undefined viram "".
 * @returns {string} Texto seguro para inserir em innerHTML ou atributos.
 */
export function esc(text) {
  return String(text ?? "").replace(/[&<>"']/g, (c) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  }[c]));
}

/**
 * Trunca texto com reticências se exceder n caracteres.
 * @param {unknown} text - Valor qualquer.
 * @param {number} n - Tamanho máximo (sem contar a elipse).
 * @returns {string} Texto truncado.
 */
export function truncate(text, n) {
  const s = String(text ?? "");
  return s.length > n ? `${s.slice(0, n)}…` : s;
}

/**
 * Executa `fetcher` periodicamente, chamando `onUpdate` com o resultado,
 * até que `onStop` retorne true ou o cancelador seja invocado.
 *
 * @param {() => Promise<unknown>} fetcher - Função assíncrona que retorna o dado observado.
 * @param {(data: unknown) => void} onUpdate - Callback chamado a cada amostra bem-sucedida.
 * @param {(data: unknown) => boolean} onStop - Retorna true para parar o polling.
 * @param {number} [intervalMs=1500] - Intervalo entre amostras em milissegundos.
 * @returns {() => void} Função de cancelamento (para novas chamadas e limpa o timer).
 */
export function poll(fetcher, onUpdate, onStop, intervalMs = 1500) {
  let stopped = false;
  let timer = null;
  const tick = async () => {
    if (stopped) return;
    try {
      const data = await fetcher();
      if (stopped) return;
      onUpdate(data);
      if (onStop(data)) { stopped = true; return; }
    } catch {
      // erros isolados: próxima amostra tenta de novo
    }
    if (!stopped) timer = setTimeout(tick, intervalMs);
  };
  tick();
  return () => { stopped = true; if (timer) clearTimeout(timer); };
}
```

**Step 4: Rodar para ver passar**

Run: `npm test`
Expected: PASS — 7 testes verdes (5 helpers + 2 poll).

**Step 5: Commit**

```bash
git add package.json src/prompt_wizard/static/utils.js tests/static/utils.test.js
git commit -m "chore: helpers puros do frontend com testes node:test"
```

---

### Task 3: Reescrita do `app.js` (tabs ARIA, listas, loading, erros, polling)

**Files:**
- Modify: `src/prompt_wizard/static/app.js`

**Step 1:** Substituir o arquivo inteiro por esta versão final (importa `utils.js`; tabs com navegação por setas/Home/End sincronizando `aria-selected`; `.list-item` vira `<button>` com delegação de eventos — acessível ao teclado e CSP-friendly; empty states; submits com guard de duplo envio e "Enviando…"; erros inline via `#error-msg`; polling 1.5s com cancelamento ao navegar; status em pt-BR; tabelas com `thead`/`tbody`/`scope="col"` e `title` nos truncados):

```js
import { esc, statusClass, statusLabel, truncate, poll } from "./utils.js";

const API = "/api";
const POLL_MS = 1500;
const TERMINAL = ["completed", "failed", "stopped"];

const $ = (id) => document.getElementById(id);

let runPollCancel = null;
let evalPollCancel = null;

async function jfetch(url, options = {}) {
  const res = await fetch(url, options);
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      msg = body.detail || msg;
    } catch {
      /* ignore */
    }
    throw new Error(msg);
  }
  return res.status === 204 ? null : res.json();
}

/* ---------- feedback ---------- */

function showError(message) {
  $("error-msg").textContent = message;
  $("error-msg").hidden = false;
}

function clearError() {
  $("error-msg").hidden = true;
  $("error-msg").textContent = "";
}

/* ---------- tabs ---------- */

const tabs = Array.from(document.querySelectorAll(".tab"));

function activateTab(btn) {
  if (runPollCancel) { runPollCancel(); runPollCancel = null; }
  if (evalPollCancel) { evalPollCancel(); evalPollCancel = null; }
  tabs.forEach((b) => {
    const on = b === btn;
    b.classList.toggle("active", on);
    b.setAttribute("aria-selected", String(on));
  });
  document.querySelectorAll(".view").forEach((v) =>
    v.classList.toggle("active", v.id === `view-${btn.dataset.tab}`)
  );
  if (btn.dataset.tab === "gerar") loadRuns();
  else loadEvaluations();
}

tabs.forEach((btn) => {
  btn.addEventListener("click", () => activateTab(btn));
  btn.addEventListener("keydown", (e) => {
    const idx = tabs.indexOf(btn);
    let next = null;
    if (e.key === "ArrowRight" || e.key === "ArrowDown") next = tabs[(idx + 1) % tabs.length];
    if (e.key === "ArrowLeft" || e.key === "ArrowUp") next = tabs[(idx - 1 + tabs.length) % tabs.length];
    if (e.key === "Home") next = tabs[0];
    if (e.key === "End") next = tabs[tabs.length - 1];
    if (next) {
      e.preventDefault();
      next.focus();
      activateTab(next);
    }
  });
});

/* ---------- modo 1: runs ---------- */

async function loadRuns() {
  try {
    const runs = await jfetch(`${API}/runs`);
    if (runs.length === 0) {
      $("runs-list").textContent = "Nenhuma run ainda.";
      return;
    }
    $("runs-list").innerHTML = runs
      .map(
        (r) => `<button type="button" class="list-item" data-id="${esc(String(r.id))}" title="${esc(truncate(r.desired_output, 200))}">
            <span>#${esc(String(r.id))} · ${esc(truncate(r.desired_output, 60))}</span>
            <span class="${statusClass(r.status)}">${esc(statusLabel(r.status))}</span>
          </button>`
      )
      .join("");
  } catch (e) {
    showError(e.message);
  }
}

$("runs-list").addEventListener("click", (e) => {
  const item = e.target.closest(".list-item");
  if (item) location.hash = `run=${item.dataset.id}`;
});

function renderRunHeader(run) {
  $("detail-id").textContent = run.id;
  $("detail-status").textContent = statusLabel(run.status);
  $("detail-status").className = statusClass(run.status);
  $("detail-score").textContent = run.best_score ?? "—";
  $("detail-prompt").textContent = run.best_prompt || "(sem prompt)";
  $("btn-start").hidden = !["pending", "stopped"].includes(run.status);
  $("btn-stop").hidden = !["pending", "running"].includes(run.status);
}

async function renderRunIterations(id) {
  const iters = await jfetch(`${API}/runs/${id}/iterations`);
  $("detail-iterations").innerHTML =
    `<thead><tr>
      <th scope="col">#</th><th scope="col">Status</th><th scope="col">Score</th>
      <th scope="col">Prompt</th><th scope="col">Feedback</th>
    </tr></thead><tbody>` +
    iters
      .map(
        (i) => `<tr>
          <td>${i.number}</td>
          <td class="${statusClass(i.status)}">${esc(statusLabel(i.status))}</td>
          <td>${i.score ?? "—"}</td>
          <td title="${esc(i.prompt || "")}">${esc(truncate(i.prompt || "", 120))}</td>
          <td>${esc(i.feedback || "")}</td>
        </tr>`
      )
      .join("") +
    "</tbody>";
}

async function refreshRun(id) {
  $("run-detail").setAttribute("aria-busy", "true");
  try {
    const run = await jfetch(`${API}/runs/${id}`);
    renderRunHeader(run);
    await renderRunIterations(id);
  } catch (e) {
    showError(e.message);
  } finally {
    $("run-detail").removeAttribute("aria-busy");
  }
}

function selectRun(id) {
  if (runPollCancel) runPollCancel();
  if (evalPollCancel) { evalPollCancel(); evalPollCancel = null; }
  $("run-detail").hidden = false;
  refreshRun(id).catch(() => {});
  runPollCancel = poll(
    () => jfetch(`${API}/runs/${id}`),
    (run) => {
      renderRunHeader(run);
      renderRunIterations(id).catch(() => {});
    },
    (run) => TERMINAL.includes(run.status),
    POLL_MS
  );
}

window.addEventListener("hashchange", () => {
  const m = location.hash.match(/^#run=(\d+)$/);
  if (m) selectRun(m[1]);
});

async function handleAction(action, onOk) {
  clearError();
  try {
    await action();
    await onOk();
  } catch (err) {
    showError(err.message);
  }
}

async function submitForm(form, action, onOk) {
  clearError();
  const btn = form.querySelector('button[type="submit"]');
  if (btn.disabled) return;
  btn.disabled = true;
  btn.dataset.label = btn.textContent;
  btn.textContent = "Enviando…";
  try {
    const result = await action();
    onOk(result);
  } catch (err) {
    showError(err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = btn.dataset.label;
  }
}

$("btn-start").addEventListener("click", () => {
  const id = $("detail-id").textContent;
  handleAction(() => jfetch(`${API}/runs/${id}/start`, { method: "POST" }), () => refreshRun(id));
});

$("btn-stop").addEventListener("click", () => {
  const id = $("detail-id").textContent;
  handleAction(() => jfetch(`${API}/runs/${id}/stop`, { method: "POST" }), () => refreshRun(id));
});

$("form-gerar").addEventListener("submit", (e) => {
  e.preventDefault();
  const body = {
    desired_output: $("desired-output").value,
    context_input: $("context-input").value,
  };
  if ($("profile-name").value) body.profile_name = $("profile-name").value;
  if ($("target-score").value) body.target_score = Number($("target-score").value);
  if ($("max-iterations").value) body.max_iterations = Number($("max-iterations").value);
  submitForm(
    $("form-gerar"),
    () =>
      jfetch(`${API}/runs`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      }),
    (run) => {
      location.hash = `run=${run.id}`;
      loadRuns();
    }
  );
});

/* ---------- modo 2: avaliações ---------- */

async function loadEvaluations() {
  try {
    const evals = await jfetch(`${API}/evaluations`);
    if (evals.length === 0) {
      $("evals-list").textContent = "Nenhuma avaliação ainda.";
      return;
    }
    $("evals-list").innerHTML = evals
      .map(
        (ev) => `<button type="button" class="list-item" data-id="${esc(String(ev.id))}">
            <span>#${esc(String(ev.id))} · ${ev.total_rows} linhas</span>
            <span class="${statusClass(ev.status)}">${esc(statusLabel(ev.status))}</span>
          </button>`
      )
      .join("");
  } catch (e) {
    showError(e.message);
  }
}

$("evals-list").addEventListener("click", (e) => {
  const item = e.target.closest(".list-item");
  if (item) location.hash = `eval=${item.dataset.id}`;
});

function renderEvalHeader(ev) {
  $("eval-detail-id").textContent = ev.id;
  $("eval-detail-status").textContent = statusLabel(ev.status);
  $("eval-detail-status").className = statusClass(ev.status);
  $("eval-avg").textContent = ev.avg_score ?? "—";
  $("eval-p90").textContent = ev.p90_score ?? "—";
  $("eval-btn-start").hidden = !["pending", "stopped"].includes(ev.status);
  $("eval-btn-export").hidden = !TERMINAL.includes(ev.status);
  $("eval-btn-export").href = `${API}/evaluations/${ev.id}/export`;
}

async function renderEvalRows(id) {
  const rows = await jfetch(`${API}/evaluations/${id}/rows`);
  $("eval-rows").innerHTML =
    `<thead><tr>
      <th scope="col">#</th><th scope="col">Entrada</th><th scope="col">Esperado</th>
      <th scope="col">Resposta</th><th scope="col">Lev</th><th scope="col">Cos</th>
      <th scope="col">Rouge</th><th scope="col">Score</th>
    </tr></thead><tbody>` +
    rows
      .map(
        (r) => `<tr>
          <td>${r.row_number}</td>
          <td title="${esc(r.input || "")}">${esc(truncate(r.input || "", 60))}</td>
          <td title="${esc(r.expected || "")}">${esc(truncate(r.expected || "", 60))}</td>
          <td title="${esc(r.response || "")}">${esc(truncate(r.response || "", 60))}</td>
          <td>${r.levenshtein ?? "—"}</td>
          <td>${r.cosine ?? "—"}</td>
          <td>${r.rouge_l ?? "—"}</td>
          <td>${r.score ?? "—"}</td>
        </tr>`
      )
      .join("") +
    "</tbody>";
}

async function refreshEval(id) {
  $("eval-detail").setAttribute("aria-busy", "true");
  try {
    const ev = await jfetch(`${API}/evaluations/${id}`);
    renderEvalHeader(ev);
    await renderEvalRows(id);
  } catch (e) {
    showError(e.message);
  } finally {
    $("eval-detail").removeAttribute("aria-busy");
  }
}

function selectEval(id) {
  if (evalPollCancel) evalPollCancel();
  if (runPollCancel) { runPollCancel(); runPollCancel = null; }
  $("eval-detail").hidden = false;
  refreshEval(id).catch(() => {});
  evalPollCancel = poll(
    () => jfetch(`${API}/evaluations/${id}`),
    (ev) => {
      renderEvalHeader(ev);
      renderEvalRows(id).catch(() => {});
    },
    (ev) => TERMINAL.includes(ev.status),
    POLL_MS
  );
}

window.addEventListener("hashchange", () => {
  const m = location.hash.match(/^#eval=(\d+)$/);
  if (m) selectEval(m[1]);
});

$("eval-btn-start").addEventListener("click", () => {
  const id = $("eval-detail-id").textContent;
  handleAction(() => jfetch(`${API}/evaluations/${id}/start`, { method: "POST" }), () => refreshEval(id));
});

$("form-avaliar").addEventListener("submit", (e) => {
  e.preventDefault();
  const file = $("csv-file").files[0];
  if (!file) {
    showError("Selecione um arquivo CSV.");
    return;
  }
  const form = new FormData();
  form.append("file", file);
  if ($("eval-profile").value) form.append("profile_name", $("eval-profile").value);
  submitForm(
    $("form-avaliar"),
    () => jfetch(`${API}/evaluations`, { method: "POST", body: form }),
    (ev) => {
      location.hash = `eval=${ev.id}`;
      loadEvaluations();
    }
  );
});

/* ---------- inicialização ---------- */
const initMatch = location.hash.match(/^#(run|eval)=(\d+)$/);
if (initMatch) {
  if (initMatch[1] === "run") {
    $("tab-gerar").classList.add("active");
    $("tab-avaliar").classList.remove("active");
    $("tab-gerar").setAttribute("aria-selected", "true");
    $("tab-avaliar").setAttribute("aria-selected", "false");
    $("view-gerar").classList.add("active");
    $("view-avaliar").classList.remove("active");
    selectRun(initMatch[2]);
  } else {
    $("tab-avaliar").classList.add("active");
    $("tab-gerar").classList.remove("active");
    $("tab-avaliar").setAttribute("aria-selected", "true");
    $("tab-gerar").setAttribute("aria-selected", "false");
    $("view-avaliar").classList.add("active");
    $("view-gerar").classList.remove("active");
    selectEval(initMatch[2]);
  }
} else {
  loadRuns();
}
```

**Step 2:** Verificação — `pytest tests/test_static.py::test_static_js -q` (app.js usa `/api`, não `/api/v1`) e `npm test` (regressão dos helpers + poll). Não há runtime JS no pytest; comportamento do DOM é validado manualmente na Task 6.

**Step 3:** Commit

```bash
git add src/prompt_wizard/static/app.js
git commit -m "spa: a11y e ux no app.js (tabs ARIA, listas em botão, loading, erros inline, polling 1.5s)"
```

---

### Task 4: Reforço do `style.css` (foco, toque, responsivo, microcopy)

**Files:**
- Modify: `src/prompt_wizard/static/style.css`

**Step 1:** Substituir o arquivo inteiro por esta versão final (token `--run`, skip link, `:focus-visible`, hover/active com transição 200ms, `prefers-reduced-motion`, alvo mínimo 44px, reset de `.list-item` como botão, `.error`, `.table-scroll`, tipografia escala 1.25/line-height 1.625/65ch, breakpoints mobile-first 768/1024/1440):

```css
:root {
  --bg: #f6f7f9;
  --fg: #1c2430;
  --muted: #5b6675;
  --accent: #2563eb;
  --border: #d8dee7;
  --ok: #15803d;
  --warn: #b45309;
  --err: #b91c1c;
  --run: #7c3aed;
}

* { box-sizing: border-box; }

body {
  margin: 0;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  background: var(--bg);
  color: var(--fg);
  font-size: 100%;
  line-height: 1.625;
}

h1, h2, h3 { line-height: 1.25; }
h1 { font-size: 1.25rem; }
h2 { font-size: 1.25rem; }
h3 { font-size: 1rem; }

p { max-width: 65ch; }
pre, table { max-width: 100%; }

/* ------ acessibilidade ------ */

.skip-link {
  position: absolute;
  left: -9999px;
  top: 0;
  background: #fff;
  color: var(--accent);
  padding: 0.75rem 1rem;
  border-radius: 0 0 6px 0;
  z-index: 20;
}
.skip-link:focus { left: 0; }

:focus-visible {
  outline: 2px solid var(--accent);
  outline-offset: 2px;
}

@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after {
    transition: none !important;
    animation: none !important;
  }
}

/* ------ layout ------ */

header {
  display: flex;
  align-items: center;
  gap: 2rem;
  padding: 1rem 2rem;
  background: #fff;
  border-bottom: 1px solid var(--border);
}

header h1 { margin: 0; }

main { margin: 0 auto; padding: 2rem; }

.view { display: none; }
.view.active { display: block; }

/* ------ tabs ------ */

.tab {
  border: 1px solid var(--border);
  background: #fff;
  padding: 0.65rem 1.25rem;
  border-radius: 6px;
  cursor: pointer;
  min-height: 44px;
  transition: background-color 200ms, border-color 200ms, color 200ms;
}
.tab.active { background: var(--accent); color: #fff; border-color: var(--accent); }
.tab:not(.active):hover { background: #eff6ff; border-color: var(--accent); }

/* ------ forms ------ */

form {
  background: #fff;
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 1.25rem;
  margin-bottom: 1.5rem;
}

label { display: block; margin-bottom: 0.75rem; font-weight: 600; }

textarea, input[type="text"], input[type="number"] {
  display: block;
  width: 100%;
  margin-top: 0.25rem;
  padding: 0.6rem;
  border: 1px solid var(--border);
  border-radius: 6px;
  font: inherit;
  min-height: 44px;
}

.row { display: flex; gap: 1rem; }
.row label { flex: 1; }

button {
  background: var(--accent);
  color: #fff;
  border: 0;
  padding: 0.65rem 1.25rem;
  border-radius: 6px;
  cursor: pointer;
  font: inherit;
  font-weight: 600;
  min-height: 44px;
  transition: background-color 200ms;
}
button:not(:disabled):hover { background: #1d4ed8; }
button:disabled { opacity: 0.6; cursor: not-allowed; }
button.secondary { background: #fff; color: var(--fg); border: 1px solid var(--border); }
button.secondary:not(:disabled):hover { background: #f3f4f6; }

/* ------ tabelas ------ */

.table-scroll { overflow-x: auto; }

table {
  width: 100%;
  border-collapse: collapse;
  background: #fff;
  border: 1px solid var(--border);
  border-radius: 8px;
  margin-top: 1rem;
}

th, td { padding: 0.5rem 0.75rem; border-bottom: 1px solid var(--border); text-align: left; vertical-align: top; }
th { background: #f0f3f7; font-weight: 600; }

pre {
  background: #fff;
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 1rem;
  white-space: pre-wrap;
  word-break: break-word;
}

/* ------ status ------ */

.status-ok { color: var(--ok); }
.status-warn { color: var(--warn); }
.status-err { color: var(--err); }
.status-run { color: var(--run); }

/* ------ listas ------ */

.list-item {
  width: 100%;
  font: inherit;
  text-align: left;
  color: var(--fg);
  background: #fff;
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 0.75rem 1rem;
  margin-bottom: 0.5rem;
  display: flex;
  justify-content: space-between;
  gap: 1rem;
  cursor: pointer;
  min-height: 44px;
  transition: background-color 200ms, border-color 200ms;
}
.list-item:hover { border-color: var(--accent); background: #f9fafb; }

/* ------ feedback ------ */

.error {
  background: #fef2f2;
  border: 1px solid var(--err);
  color: var(--err);
  border-radius: 6px;
  padding: 0.75rem 1rem;
  margin-bottom: 1rem;
}

.hidden { display: none !important; }

/* ------ responsivo (mobile-first) ---- */

/* default = mobile; .row empilha, header compacto */
.row { flex-direction: column; gap: 0; }
header { flex-wrap: wrap; gap: 0.5rem 1rem; }
main { padding: 1rem; max-width: 100%; }

@media (min-width: 768px) {
  .row { flex-direction: row; gap: 1rem; }
  main { padding: 2rem; }
  h1, h2 { font-size: 1.25rem; }
}

@media (min-width: 1024px) {
  main { max-width: 1100px; }
  h1 { font-size: 1.5rem; }
  h2 { font-size: 1.5rem; }
}

@media (min-width: 1440px) {
  main { max-width: 1280px; }
}
```

**Step 2:** Verificação — `pytest tests/test_static.py::test_static_css -q` (ainda contém `--accent`). Contrastes já validados: `--muted` #5b6675 sobre `--bg` #f6f7f9 = 5.44:1; branco sobre `--accent` #2563eb = 5.17:1; e `--ok` #15803d, `--warn` #b45309, `--err` #b91c1c também validados ≥4.5:1 sobre branco (novos valores, WCAG 1.4.3 AA).

**Step 3:** Commit

```bash
git add src/prompt_wizard/static/style.css
git commit -m "spa: a11y no css (focus, hover, toque 44px, responsivo, reduced-motion)"
```

---

### Task 5: Extensão do `test_static.py`

**Files:**
- Modify: `tests/test_static.py`

**Step 1:** Adicionar ao final do arquivo:

```python
def test_static_utils_served(client):
    res = client.get("/static/utils.js")
    assert res.status_code == 200
    assert "statusLabel" in res.text


def test_index_has_skip_link(client):
    res = client.get("/")
    assert 'class="skip-link"' in res.text
    assert 'id="main"' in res.text
```

**Step 2:** Rodar para ver passar

Run: `pytest tests/test_static.py -q`
Expected: PASS — 6 testes verdes.

**Step 3:** Commit

```bash
git add tests/test_static.py
git commit -m "test: regressão das estáticas (utils.js servido, skip link)"
```

---

### Task 6: Validação final integrada

**Files:**
- Sem alterações de código.

**Step 1:** Rodar as duas suítes completas

Run: `pytest -q` e em seguida `npm test`
Expected: todos PASS — backend sem regressão; helpers JS verdes.

**Step 2:** Checklist manual no navegador (`uvicorn prompt_wizard.main:create_app --factory` em http://localhost:8000):

- [ ] **375px e 768px**: `.row` empilha; tabelas rolam dentro de `.table-scroll` sem scroll horizontal da página; header quebra em duas linhas.
- [ ] **1024px e 1440px**: layout como antes; nada quebra.
- [ ] **Só-teclado**: Tab percorre skip-link → tabs → formulário → lista; Enter ativa botões; setas ← → e Home/End trocam abas; `:focus-visible` visível em todos os interativos; list-items navegáveis com Enter.
- [ ] **VoiceOver**: abre a aba "Gerar Prompt", anuncia "selecionado"; mudanças de status em execução são anunciadas via `aria-live`; erro de submit aparece em `role="alert"`.
- [ ] **Duplo envio**: ao criar um run, o botão desabilita e mostra "Enviando…".
- [ ] **Erro inline**: desconectar o backend e submeter → mensagem vermelha no topo (sem `alert()`).
- [ ] **Polling**: durante um run em execução, o painel atualiza status a cada 1.5s sem recarregar a página; ao atingir status terminal, o polling para; ao navegar entre runs/avaliações, o polling anterior é cancelado.
- [ ] **Reduced motion**: ativar "Reduzir movimento" no SO → transições ausentes, sem quebras.

**Step 3:** Sem equência de commit adicional — os commits intermediários já documentam cada tarefa.

---

## Fora de escopo

- Backend/API (`main.py` inalterado quanto a rotas; apenas as estáticas são servidas de `src/prompt_wizard/static/`).
- Novos estilos visuais, dark mode, bibliotecas de componentes, build tooling.
- Testes E2E no navegador (Playwright não está no stack do projeto).

## Regras de verificação

- **NUNCA** commitar o presente arquivo de plano sem consultar o usuário (AGENTS.md).
- Antes de cada commit de código, rodar a suíte correspondente (`pytest` e/ou `npm test`) e confirmar a saída.