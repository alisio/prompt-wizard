/**
 * @file Prompt Wizard SPA — main application.
 *
 * Tab-based UI with two sections: Runs (gerações) and Evaluations (avaliações).
 * Uses polling (no server-sent events) for live status updates.
 *
 * @module static/app
 */

import { api, poll, escapeHtml, formatScore } from './utils.js';

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/** Default LLM profile sent when creating evaluations. */
const DEFAULT_PROFILE = 'gpt-4o';

// ---------------------------------------------------------------------------
// Module state
// ---------------------------------------------------------------------------

/** @type {(() => void) | null} */
let currentRunPoll = null;

/** @type {(() => void) | null} */
let currentEvalPoll = null;

/** ID of the currently selected run. */
let selectedRunId = null;

/** ID of the currently selected evaluation. */
let selectedEvalId = null;

/** @type {string} */
let previousRunStatus = '';

/** @type {string} */
let previousEvalStatus = '';

/** @type {number} */
let previousEvalProcessedRows = 0;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/**
 * Announce a message to screen readers.
 * @param {string} message
 */
function announce(message) {
  const announcer = document.getElementById('status-announcer');
  if (announcer) {
    announcer.textContent = '';
    // Use setTimeout to ensure the empty textContent is processed before
    // setting the new message, triggering the screen reader announcement.
    setTimeout(() => {
      announcer.textContent = message;
    }, 50);
  }
}

/**
 * Format an ISO date string for display (locale pt-BR).
 * @param {string | null | undefined} iso
 * @returns {string}
 */
function formatDate(iso) {
  if (!iso) return '—';
  try {
    const d = new Date(iso);
    return d.toLocaleString('pt-BR');
  } catch {
    return iso;
  }
}

/**
 * Build a status badge HTML string.
 * @param {string} status
 * @returns {string}
 */
function statusBadge(status) {
  const cls = `status-badge status-${escapeHtml(status)}`;
  const labels = {
    pending: 'Pendente',
    running: 'Executando',
    completed: 'Concluído',
    failed: 'Falhou',
    stopped: 'Parado',
  };
  const label = labels[status] || status;
  return `<span class="${cls}">${escapeHtml(label)}</span>`;
}

/**
 * Show an alert message in the given container element.
 * @param {HTMLElement} container
 * @param {'success' | 'error'} type
 * @param {string} message
 */
function showAlert(container, type, message) {
  const existing = container.querySelector('.alert');
  if (existing) existing.remove();

  const div = document.createElement('div');
  div.className = `alert alert-${type}`;
  div.textContent = message;
  container.prepend(div);

  // Auto-dismiss after 5 seconds
  setTimeout(() => div.remove(), 5000);
}

// ---------------------------------------------------------------------------
// Tabs
// ---------------------------------------------------------------------------

/**
 * Set up tab switching with proper ARIA attributes.
 */
function initTabs() {
  const tablist = document.querySelector('[role="tablist"]');
  if (!tablist) return;

  const tabs = /** @type {NodeListOf<HTMLElement>} */ (
    tablist.querySelectorAll('[role="tab"]')
  );

  /** @param {HTMLElement} tab */
  function activateTab(tab) {
    const panelId = tab.getAttribute('aria-controls');
    const panel = document.getElementById(panelId);
    if (!panel) return;

    // Deactivate all tabs
    tabs.forEach((t) => {
      t.setAttribute('aria-selected', 'false');
      t.setAttribute('tabindex', '-1');
    });

    // Hide all panels
    document.querySelectorAll('[role="tabpanel"]').forEach((p) => {
      p.setAttribute('hidden', '');
    });

    // Activate selected
    tab.setAttribute('aria-selected', 'true');
    tab.setAttribute('tabindex', '0');
    tab.focus();
    if (panel) panel.removeAttribute('hidden');
  }

  tabs.forEach((tab) => {
    tab.addEventListener('click', () => activateTab(tab));

    tab.addEventListener('keydown', (e) => {
      const currentIndex = Array.prototype.indexOf.call(tabs, tab);

      /** @type {HTMLElement | null} */
      let nextTab = null;

      if (e.key === 'ArrowRight') {
        nextTab = tabs[(currentIndex + 1) % tabs.length];
      } else if (e.key === 'ArrowLeft') {
        nextTab = tabs[(currentIndex - 1 + tabs.length) % tabs.length];
      } else if (e.key === 'Home') {
        nextTab = tabs[0];
      } else if (e.key === 'End') {
        nextTab = tabs[tabs.length - 1];
      }

      if (nextTab) {
        e.preventDefault();
        activateTab(nextTab);
      }
    });
  });

  // Activate first tab by default
  if (tabs[0]) activateTab(tabs[0]);
}

// =========================================================================
// Runs
// =========================================================================

/**
 * Fetch and render the runs list.
 */
async function loadRunList() {
  const container = document.getElementById('run-list');
  if (!container) return;

  try {
    const runs = await api('/runs');
    renderRunList(container, runs);
  } catch (err) {
    container.innerHTML = `<p class="alert alert-error">Erro ao carregar gerações: ${escapeHtml(err.message)}</p>`;
  }
}

/**
 * Render the runs list into the given container.
 * @param {HTMLElement} container
 * @param {Array<object>} runs
 */
function renderRunList(container, runs) {
  if (!runs || runs.length === 0) {
    container.innerHTML = '<p class="empty-msg">Nenhuma geração iniciada ainda.</p>';
    return;
  }

  const items = runs
    .map(
      (r) => `
    <article class="run-item" data-run-id="${escapeHtml(String(r.id))}" tabindex="0" role="button" aria-label="Ver detalhes da geração #${escapeHtml(String(r.id))}">
      <div class="run-item-info">
        <div class="run-item-id">#${escapeHtml(String(r.id))}</div>
        <div class="run-item-status">${statusBadge(r.status)}</div>
      </div>
      <div class="run-item-score">${formatScore(r.best_score)}</div>
      <div class="run-item-date">${formatDate(r.created_at)}</div>
    </article>`
    )
    .join('');

  container.innerHTML = `<div class="list-items">${items}</div>`;

  // Click/keyboard handlers on each run item
  container.querySelectorAll('.run-item').forEach((el) => {
    el.addEventListener('click', () => {
      const rid = Number(el.dataset.runId);
      if (!Number.isNaN(rid)) selectRun(rid);
    });
    el.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        const rid = Number(el.dataset.runId);
        if (!Number.isNaN(rid)) selectRun(rid);
      }
    });
  });
}

/**
 * Select a run and load its detail.
 * @param {number} runId
 */
async function selectRun(runId) {
  // Cancel previous polling (run + cross-cancel eval)
  if (currentRunPoll) {
    currentRunPoll();
    currentRunPoll = null;
  }
  if (currentEvalPoll) {
    currentEvalPoll();
    currentEvalPoll = null;
  }

  selectedRunId = runId;
  const detailEl = document.getElementById('run-detail');
  if (!detailEl) return;

  detailEl.setAttribute('aria-busy', 'true');
  detailEl.innerHTML = '<p class="loading-msg">Carregando detalhes...</p>';

  try {
    const run = await api(`/runs/${runId}`);
    detailEl.setAttribute('aria-busy', 'false');
    renderRunDetail(detailEl, run);

    // Start polling if active
    if (run.status === 'running' || run.status === 'pending') {
      startRunPoll(runId);
    }
  } catch (err) {
    detailEl.setAttribute('aria-busy', 'false');
    detailEl.innerHTML = `<p class="alert alert-error">Erro ao carregar detalhes: ${escapeHtml(err.message)}</p>`;
  }
}

/**
 * Render the run detail view — full render (initial load or new selection).
 * @param {HTMLElement} container
 * @param {object} run
 */
function renderRunDetail(container, run) {
  container.innerHTML = `
    <div id="run-header-container"></div>
    <div style="margin-top:var(--spacing-md)">
      <div class="detail-label">Iterações</div>
      <div id="iterations-container">
        <p class="loading-msg">Carregando iterações...</p>
      </div>
    </div>
  `;

  renderRunHeader(container, run);
  loadIterations(run.id);
}

/**
 * Render only the run header section (status, score, actions).
 * Used on poll ticks to avoid full DOM replacement.
 * @param {HTMLElement} container
 * @param {object} run
 */
function renderRunHeader(container, run) {
  const headerEl = container.querySelector('#run-header-container');
  if (!headerEl) return;

  headerEl.innerHTML = `
    <div class="detail-grid">
      <div>
        <div class="detail-label">ID</div>
        <div class="detail-value">#${escapeHtml(String(run.id))}</div>
      </div>
      <div>
        <div class="detail-label">Status</div>
        <div class="detail-value">${statusBadge(run.status)}</div>
      </div>
      <div>
        <div class="detail-label">Score</div>
        <div class="detail-value" style="font-weight:700;font-size:1.2rem">${formatScore(run.best_score)}</div>
      </div>
      <div>
        <div class="detail-label">Criada em</div>
        <div class="detail-value">${formatDate(run.created_at)}</div>
      </div>
    </div>
    <div>
      <div class="detail-label">Saída desejada</div>
      <div class="detail-value-mono">${escapeHtml(run.desired_output || '')}</div>
    </div>
    ${run.best_prompt ? `
    <div style="margin-top:var(--spacing-md)">
      <div class="detail-label">Melhor prompt</div>
      <div class="detail-value-mono">${escapeHtml(run.best_prompt)}</div>
    </div>` : ''}
    ${run.context_input ? `
    <div style="margin-top:var(--spacing-md)">
      <div class="detail-label">Contexto</div>
      <div class="detail-value-mono">${escapeHtml(run.context_input)}</div>
    </div>` : ''}
    <div class="detail-actions">
      ${
        run.status === 'pending' || run.status === 'stopped' || run.status === 'failed'
          ? `<button class="btn btn-primary btn-sm" data-action="start-run">Iniciar geração</button>`
          : ''
      }
      ${
        run.status === 'running'
          ? `<button class="btn btn-danger btn-sm" data-action="stop-run">Parar</button>`
          : ''
      }
    </div>
  `;

  // Wire action buttons
  container.querySelector('[data-action="start-run"]')?.addEventListener('click', () => startRun(run.id));
  container.querySelector('[data-action="stop-run"]')?.addEventListener('click', () => stopRun(run.id));
}

/**
 * Load iterations for a run.
 * @param {number} runId
 */
async function loadIterations(runId) {
  const container = document.getElementById('iterations-container');
  if (!container) return;

  try {
    const iters = await api(`/runs/${runId}/iterations`);
    renderIterations(container, iters);
  } catch (err) {
    container.innerHTML = `<p class="alert alert-error">Erro: ${escapeHtml(err.message)}</p>`;
  }
}

/**
 * Render iterations table.
 * @param {HTMLElement} container
 * @param {Array<object>} iters
 */
function renderIterations(container, iters) {
  if (!iters || iters.length === 0) {
    container.innerHTML = '<p class="muted">Nenhuma iteração ainda.</p>';
    return;
  }

  const rows = iters
    .map(
      (it) => `
    <tr>
      <td>${escapeHtml(String(it.number))}</td>
      <td>${formatScore(it.score)}</td>
      <td><div class="detail-value-mono" style="max-height:80px">${escapeHtml(it.prompt || '')}</div></td>
      <td><div class="detail-value-mono" style="max-height:80px">${escapeHtml(it.feedback || '')}</div></td>
    </tr>`
    )
    .join('');

  container.innerHTML = `
    <div class="table-wrap">
      <table class="data-table">
        <thead>
          <tr>
            <th>#</th>
            <th>Score</th>
            <th>Prompt</th>
            <th>Feedback</th>
          </tr>
        </thead>
        <tbody>${rows}</tbody>
      </table>
    </div>`;
}

/**
 * Start polling a run's status.
 * @param {number} runId
 */
function startRunPoll(runId) {
  if (currentRunPoll) currentRunPoll();

  currentRunPoll = poll(
    () => api(`/runs/${runId}`),
    (data) => {
      const detailEl = document.getElementById('run-detail');
      if (!detailEl) return;

      detailEl.setAttribute('aria-busy', 'true');

      renderRunHeader(detailEl, data);
      updateRunListItem(data);

      // Reload iterations only when status transitions to terminal
      const isTerminal = data.status === 'completed' || data.status === 'failed' || data.status === 'stopped';
      const statusChanged = previousRunStatus !== data.status;
      if (statusChanged && isTerminal && previousRunStatus !== '') {
        loadIterations(runId);
      }
      previousRunStatus = data.status;

      detailEl.setAttribute('aria-busy', 'false');
    },
    (data) => data.status === 'completed' || data.status === 'failed' || data.status === 'stopped',
    1500,
  );
}

/**
 * Update a single run item in the list (without re-rendering the whole list).
 * @param {object} run
 */
function updateRunListItem(run) {
  const item = document.querySelector(`.run-item[data-run-id="${run.id}"]`);
  if (!item) return;

  const statusEl = item.querySelector('.run-item-status');
  const scoreEl = item.querySelector('.run-item-score');
  if (statusEl) statusEl.innerHTML = statusBadge(run.status);
  if (scoreEl) scoreEl.textContent = formatScore(run.best_score);
}

/**
 * Start a run.
 * @param {number} runId
 */
async function startRun(runId) {
  try {
    await api(`/runs/${runId}/start`, { method: 'POST' });
    announce('Geração iniciada');
    // Reload detail and start polling
    await selectRun(runId);
    loadRunList();
  } catch (err) {
    const detailEl = document.getElementById('run-detail');
    if (detailEl) showAlert(detailEl, 'error', `Erro ao iniciar: ${err.message}`);
  }
}

/**
 * Stop a run.
 * @param {number} runId
 */
async function stopRun(runId) {
  try {
    await api(`/runs/${runId}/stop`, { method: 'POST' });
    announce('Geração parada');
    // Cancel polling and reload
    if (currentRunPoll) {
      currentRunPoll();
      currentRunPoll = null;
    }
    await selectRun(runId);
    loadRunList();
  } catch (err) {
    const detailEl = document.getElementById('run-detail');
    if (detailEl) showAlert(detailEl, 'error', `Erro ao parar: ${err.message}`);
  }
}

/**
 * Create a new run from the form.
 * @param {Event} e
 */
async function createRun(e) {
  e.preventDefault();

  const form = /** @type {HTMLFormElement} */ (e.target);
  const data = new FormData(form);

  /** @type {Record<string, unknown>} */
  const body = { desired_output: data.get('desired_output') };

  const ctx = data.get('context_input');
  if (ctx) body.context_input = ctx;

  const score = data.get('target_score');
  if (score) body.target_score = Number(score);

  const maxIter = data.get('max_iterations');
  if (maxIter) body.max_iterations = Number(maxIter);

  const submitBtn = form.querySelector('button[type="submit"]');
  if (submitBtn) submitBtn.disabled = true;

  try {
    const run = await api('/runs', {
      method: 'POST',
      body: JSON.stringify(body),
    });

    const runDetail = document.getElementById('run-detail');
    if (runDetail) {
      runDetail.setAttribute('aria-busy', 'false');
      runDetail.innerHTML = `<p class="muted">Selecione uma geração para ver detalhes.</p>`;
    }

    form.reset();
    announce(`Geração #${run.id} criada`);
    loadRunList();

    // Auto-select the new run
    if (run.id) selectRun(run.id);
  } catch (err) {
    const card = form.closest('.card');
    if (card) showAlert(card, 'error', `Erro ao criar: ${err.message}`);
  } finally {
    if (submitBtn) submitBtn.disabled = false;
  }
}

// =========================================================================
// Evaluations
// =========================================================================

/**
 * Fetch and render the evaluations list.
 */
async function loadEvalList() {
  const container = document.getElementById('eval-list');
  if (!container) return;

  try {
    const evals = await api('/evaluations');
    renderEvalList(container, evals);
  } catch (err) {
    container.innerHTML = `<p class="alert alert-error">Erro ao carregar avaliações: ${escapeHtml(err.message)}</p>`;
  }
}

/**
 * Render the evaluations list.
 * @param {HTMLElement} container
 * @param {Array<object>} evals
 */
function renderEvalList(container, evals) {
  if (!evals || evals.length === 0) {
    container.innerHTML = '<p class="empty-msg">Nenhuma avaliação iniciada ainda.</p>';
    return;
  }

  const items = evals
    .map(
      (ev) => `
    <article class="eval-item" data-eval-id="${escapeHtml(String(ev.id))}" tabindex="0" role="button" aria-label="Ver detalhes da avaliação #${escapeHtml(String(ev.id))}">
      <div class="eval-item-info">
        <div class="run-item-id">#${escapeHtml(String(ev.id))}</div>
        <div class="eval-item-csv" title="${escapeHtml(ev.csv_path || '')}">${escapeHtml(ev.csv_path || '')}</div>
        <div class="run-item-status">${statusBadge(ev.status)}</div>
      </div>
      <div class="eval-item-score">${formatScore(ev.avg_score)}</div>
      <div class="run-item-date">${formatDate(ev.created_at)}</div>
    </article>`
    )
    .join('');

  container.innerHTML = `<div class="list-items">${items}</div>`;

  container.querySelectorAll('.eval-item').forEach((el) => {
    el.addEventListener('click', () => {
      const eid = Number(el.dataset.evalId);
      if (!Number.isNaN(eid)) selectEval(eid);
    });
    el.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        const eid = Number(el.dataset.evalId);
        if (!Number.isNaN(eid)) selectEval(eid);
      }
    });
  });
}

/**
 * Select an evaluation and load its detail.
 * @param {number} evalId
 */
async function selectEval(evalId) {
  // Cancel previous polling (eval + cross-cancel run)
  if (currentEvalPoll) {
    currentEvalPoll();
    currentEvalPoll = null;
  }
  if (currentRunPoll) {
    currentRunPoll();
    currentRunPoll = null;
  }

  selectedEvalId = evalId;
  const detailEl = document.getElementById('eval-detail');
  if (!detailEl) return;

  detailEl.setAttribute('aria-busy', 'true');
  detailEl.innerHTML = '<p class="loading-msg">Carregando detalhes...</p>';

  try {
    const ev = await api(`/evaluations/${evalId}`);
    detailEl.setAttribute('aria-busy', 'false');
    renderEvalDetail(detailEl, ev);

    if (ev.status === 'running' || ev.status === 'pending') {
      startEvalPoll(evalId);
    }
  } catch (err) {
    detailEl.setAttribute('aria-busy', 'false');
    detailEl.innerHTML = `<p class="alert alert-error">Erro ao carregar detalhes: ${escapeHtml(err.message)}</p>`;
  }
}

/**
 * Render the evaluation detail — full render (initial load or new selection).
 * @param {HTMLElement} container
 * @param {object} ev
 */
function renderEvalDetail(container, ev) {
  container.innerHTML = `
    <div id="eval-header-container"></div>
    <div style="margin-top:var(--spacing-md)">
      <div class="detail-label">Linhas</div>
      <div id="rows-container">
        <p class="loading-msg">Carregando linhas...</p>
      </div>
    </div>
  `;

  renderEvalHeader(container, ev);
  loadEvalRows(ev.id);
}

/**
 * Render only the evaluation header section (status, scores, actions).
 * Used on poll ticks to avoid full DOM replacement.
 * @param {HTMLElement} container
 * @param {object} ev
 */
function renderEvalHeader(container, ev) {
  const headerEl = container.querySelector('#eval-header-container');
  if (!headerEl) return;

  headerEl.innerHTML = `
    <div class="detail-grid">
      <div>
        <div class="detail-label">ID</div>
        <div class="detail-value">#${escapeHtml(String(ev.id))}</div>
      </div>
      <div>
        <div class="detail-label">Status</div>
        <div class="detail-value">${statusBadge(ev.status)}</div>
      </div>
      <div>
        <div class="detail-label">Média</div>
        <div class="detail-value" style="font-weight:700;font-size:1.2rem">${formatScore(ev.avg_score)}</div>
      </div>
      <div>
        <div class="detail-label">Criada em</div>
        <div class="detail-value">${formatDate(ev.created_at)}</div>
      </div>
      <div>
        <div class="detail-label">P50</div>
        <div class="detail-value">${formatScore(ev.p50_score)}</div>
      </div>
      <div>
        <div class="detail-label">P90</div>
        <div class="detail-value">${formatScore(ev.p90_score)}</div>
      </div>
      <div>
        <div class="detail-label">Processados</div>
        <div class="detail-value">${escapeHtml(String(ev.processed_rows ?? 0))} / ${escapeHtml(String(ev.total_rows ?? 0))}</div>
      </div>
      <div>
        <div class="detail-label">CSV</div>
        <div class="detail-value" style="font-size:0.85rem">${escapeHtml(ev.csv_path || '')}</div>
      </div>
    </div>
    <div class="detail-actions">
      ${
        ev.status === 'pending' || ev.status === 'stopped' || ev.status === 'failed'
          ? `<button class="btn btn-primary btn-sm" data-action="start-eval">Avaliar</button>`
          : ''
      }
      ${
        ev.status === 'running'
          ? `<button class="btn btn-danger btn-sm" data-action="stop-eval">Parar</button>`
          : ''
      }
      ${
        ev.status === 'completed'
          ? `
        <button class="btn btn-sm" data-action="export-csv">Exportar CSV</button>
        <button class="btn btn-sm" data-action="export-json">Exportar JSON</button>`
          : ''
      }
    </div>
  `;

  container.querySelector('[data-action="start-eval"]')?.addEventListener('click', () => startEval(ev.id));
  container.querySelector('[data-action="stop-eval"]')?.addEventListener('click', () => stopEval(ev.id));
  container.querySelector('[data-action="export-csv"]')?.addEventListener('click', () => exportEval(ev.id, 'csv'));
  container.querySelector('[data-action="export-json"]')?.addEventListener('click', () => exportEval(ev.id, 'json'));
}

/**
 * Load evaluation rows.
 * @param {number} evalId
 */
async function loadEvalRows(evalId) {
  const container = document.getElementById('rows-container');
  if (!container) return;

  try {
    const rows = await api(`/evaluations/${evalId}/rows`);
    renderEvalRows(container, rows);
  } catch (err) {
    container.innerHTML = `<p class="alert alert-error">Erro: ${escapeHtml(err.message)}</p>`;
  }
}

/**
 * Render evaluation rows table.
 * @param {HTMLElement} container
 * @param {Array<object>} rows
 */
function renderEvalRows(container, rows) {
  if (!rows || rows.length === 0) {
    container.innerHTML = '<p class="muted">Nenhuma linha ainda.</p>';
    return;
  }

  const tbody = rows
    .map(
      (r) => `
    <tr>
      <td>${escapeHtml(String(r.row_number))}</td>
      <td>${formatScore(r.score)}</td>
      <td><div class="detail-value-mono" style="max-height:60px">${escapeHtml(r.input || '')}</div></td>
      <td><div class="detail-value-mono" style="max-height:60px">${escapeHtml(r.expected || '')}</div></td>
      <td><div class="detail-value-mono" style="max-height:60px">${escapeHtml(r.response || '')}</div></td>
      <td>${escapeHtml(r.status || '')}</td>
    </tr>`
    )
    .join('');

  container.innerHTML = `
    <div class="table-wrap">
      <table class="data-table">
        <thead>
          <tr>
            <th>#</th>
            <th>Score</th>
            <th>Input</th>
            <th>Esperado</th>
            <th>Resposta</th>
            <th>Status</th>
          </tr>
        </thead>
        <tbody>${tbody}</tbody>
      </table>
    </div>`;
}

/**
 * Start polling an evaluation's status.
 * @param {number} evalId
 */
function startEvalPoll(evalId) {
  if (currentEvalPoll) currentEvalPoll();

  currentEvalPoll = poll(
    () => api(`/evaluations/${evalId}`),
    (data) => {
      const detailEl = document.getElementById('eval-detail');
      if (!detailEl) return;

      detailEl.setAttribute('aria-busy', 'true');

      renderEvalHeader(detailEl, data);
      updateEvalListItem(data);

      // Reload rows when processed_rows changes or status transitions to terminal
      const currentProcessed = data.processed_rows ?? 0;
      const isTerminal = data.status === 'completed' || data.status === 'failed' || data.status === 'stopped';
      const processedChanged = currentProcessed !== previousEvalProcessedRows;
      const statusChanged = previousEvalStatus !== data.status;
      if ((processedChanged || (statusChanged && isTerminal)) && previousEvalStatus !== '') {
        loadEvalRows(evalId);
      }
      previousEvalProcessedRows = currentProcessed;
      previousEvalStatus = data.status;

      detailEl.setAttribute('aria-busy', 'false');
    },
    (data) => data.status === 'completed' || data.status === 'failed' || data.status === 'stopped',
    1500,
  );
}

/**
 * Update a single eval item in the list.
 * @param {object} ev
 */
function updateEvalListItem(ev) {
  const item = document.querySelector(`.eval-item[data-eval-id="${ev.id}"]`);
  if (!item) return;

  const statusEl = item.querySelector('.run-item-status');
  const scoreEl = item.querySelector('.eval-item-score');
  if (statusEl) statusEl.innerHTML = statusBadge(ev.status);
  if (scoreEl) scoreEl.textContent = formatScore(ev.avg_score);
}

/**
 * Start an evaluation.
 * @param {number} evalId
 */
async function startEval(evalId) {
  try {
    await api(`/evaluations/${evalId}/start`, { method: 'POST' });
    announce('Avaliação iniciada');
    await selectEval(evalId);
    loadEvalList();
  } catch (err) {
    const detailEl = document.getElementById('eval-detail');
    if (detailEl) showAlert(detailEl, 'error', `Erro ao iniciar: ${err.message}`);
  }
}

/**
 * Stop an evaluation.
 * @param {number} evalId
 */
async function stopEval(evalId) {
  try {
    await api(`/evaluations/${evalId}/stop`, { method: 'POST' });
    announce('Avaliação parada');
    if (currentEvalPoll) {
      currentEvalPoll();
      currentEvalPoll = null;
    }
    await selectEval(evalId);
    loadEvalList();
  } catch (err) {
    const detailEl = document.getElementById('eval-detail');
    if (detailEl) showAlert(detailEl, 'error', `Erro ao parar: ${err.message}`);
  }
}

/**
 * Export evaluation results.
 * @param {number} evalId
 * @param {'csv' | 'json'} format
 */
async function exportEval(evalId, format) {
  // Use a direct window.location approach for file download
  // since the API returns a Content-Disposition attachment.
  window.location.href = `/api/evaluations/${evalId}/export?format=${format}`;
  announce(`Exportação ${format.toUpperCase()} iniciada`);
}

/**
 * Create a new evaluation from the form.
 * @param {Event} e
 */
async function createEval(e) {
  e.preventDefault();

  const form = /** @type {HTMLFormElement} */ (e.target);
  const data = new FormData(form);

  /** @type {Record<string, unknown>} */
  const body = {
    csv_path: data.get('csv_path'),
    target_profile: DEFAULT_PROFILE,
  };

  const msgTemplate = data.get('message_template');
  if (msgTemplate) body.message_template = msgTemplate;

  const submitBtn = form.querySelector('button[type="submit"]');
  if (submitBtn) submitBtn.disabled = true;

  try {
    const ev = await api('/evaluations', {
      method: 'POST',
      body: JSON.stringify(body),
    });

    const evalDetail = document.getElementById('eval-detail');
    if (evalDetail) {
      evalDetail.setAttribute('aria-busy', 'false');
      evalDetail.innerHTML = `<p class="muted">Selecione uma avaliação para ver detalhes.</p>`;
    }

    form.reset();
    announce(`Avaliação #${ev.id} criada`);
    loadEvalList();

    if (ev.id) selectEval(ev.id);
  } catch (err) {
    const card = form.closest('.card');
    if (card) showAlert(card, 'error', `Erro ao criar: ${err.message}`);
  } finally {
    if (submitBtn) submitBtn.disabled = false;
  }
}

// =========================================================================
// Initialization
// =========================================================================

document.addEventListener('DOMContentLoaded', () => {
  initTabs();
  loadRunList();
  loadEvalList();

  // Form handlers
  document.getElementById('run-form')?.addEventListener('submit', createRun);
  document.getElementById('eval-form')?.addEventListener('submit', createEval);
});