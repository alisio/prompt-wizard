/**
 * @file Pure helper functions for the Prompt Wizard SPA.
 *
 * All functions are side-effect-free (pure) and tested via node:test.
 *
 * @module static/utils
 */

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/** Base API path — no version prefix. */
const API = '/api';

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/**
 * Wrapper around `fetch()` for the Prompt Wizard API.
 *
 * Prepends `/api` to the path and sends JSON headers for POST/PUT/PATCH.
 * Throws an `Error` with the HTTP status code on non-2xx responses.
 *
 * @param {string} path - URL path **after** `/api` (e.g. `"/runs"`).
 * @param {object} [opts={}] - Options forwarded to `fetch()`.
 * @param {string} [opts.baseUrl] - Optional base URL (for testing).
 *   When omitted, uses relative URLs.
 * @param {string} [opts.method] - HTTP method (default `"GET"`).
 * @param {object} [opts.headers] - Extra request headers.
 * @param {unknown} [opts.body] - JSON-stringifiable body.
 * @returns {Promise<unknown>} Parsed JSON response body.
 */
export async function api(path, opts = {}) {
  const { baseUrl = '', method, headers, body, ...restOpts } = opts;
  const url = `${baseUrl}${API}${path}`;

  const fetchHeaders = {
    'Accept': 'application/json',
    ...headers,
  };

  if (body) {
    fetchHeaders['Content-Type'] = 'application/json';
  }

  const response = await fetch(url, {
    method: method ?? 'GET',
    headers: fetchHeaders,
    body: body ?? undefined,
    ...restOpts,
  });

  if (!response.ok) {
    // Read the response body to include detail if available
    let detail = '';
    try {
      const errBody = await response.json();
      detail = errBody.detail ?? '';
    } catch {
      // ignore parse errors
    }
    const msg = `HTTP ${response.status}${detail ? `: ${detail}` : ''}`;
    throw new Error(msg);
  }

  // 204 No Content — return null
  if (response.status === 204) {
    return null;
  }

  return response.json();
}

/**
 * Poll a fetcher function at a fixed interval, calling back on each tick.
 *
 * Uses chained `setTimeout` (not `setInterval`) to avoid overlapping calls.
 * If the fetcher throws (network error), the error is logged and polling
 * continues — it does NOT abort the loop.
 *
 * @param {() => Promise<unknown>} fetcher - Async function called each tick.
 * @param {(data: unknown) => void} onUpdate - Called each tick with fetcher result.
 * @param {(data: unknown) => boolean} onStop - Called each tick; return `true`
 *   to stop polling. The data parameter is the fetcher result.
 * @param {number} [intervalMs=1500] - Milliseconds between ticks.
 * @returns {() => void} Cancel function — calling it stops polling and
 *   prevents any future callbacks.
 */
export function poll(fetcher, onUpdate, onStop, intervalMs = 1500) {
  /** @type {boolean} */
  let cancelled = false;

  /** @type {ReturnType<typeof setTimeout> | null} */
  let timer = null;

  /** Schedule the next tick. */
  function schedule() {
    if (cancelled) return;
    timer = setTimeout(tick, intervalMs);
  }

  /** Execute one polling tick. */
  async function tick() {
    if (cancelled) return;

    try {
      const data = await fetcher();
      if (cancelled) return;

      onUpdate(data);

      if (onStop(data)) {
        cancelled = true;
        timer = null;
        return;
      }
    } catch (err) {
      // Log and continue — don't abort polling on transient errors
      console.warn('poll fetch failed:', err);
    }

    schedule();
  }

  // Start immediately
  schedule();

  /**
   * Cancel the polling loop.
   *
   * Safe to call multiple times. After cancellation, no further callbacks
   * will fire, even if a fetch is already in-flight.
   */
  function cancel() {
    cancelled = true;
    if (timer !== null) {
      clearTimeout(timer);
      timer = null;
    }
  }

  return cancel;
}

/**
 * Escape HTML special characters to prevent XSS.
 *
 * Converts: `&` → `&amp;`, `<` → `&lt;`, `>` → `&gt;`,
 * `"` → `&quot;`, `'` → `&#39;`.
 *
 * @param {string | null | undefined} str - Raw string to escape.
 * @returns {string} Escaped string safe for DOM insertion via `innerHTML`.
 */
export function escapeHtml(str) {
  if (str == null) return '';
  const chars = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' };
  return String(str).replace(/[&<>"']/g, (ch) => chars[ch]);
}

/**
 * Format a numeric score for display.
 *
 * - `null` / `undefined` → em-dash (`" — "`)
 * - Otherwise → 1 decimal place (e.g. `85.5`, `100.0`).
 *
 * @param {number | null | undefined} n - Score value (0–100).
 * @returns {string} Formatted display string.
 */
export function formatScore(n) {
  if (n == null) return '\u2014';
  return `${n.toFixed(1)}`;
}