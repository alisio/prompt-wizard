/**
 * Tests for static/utils.js — pure helper functions.
 *
 * These tests cover:
 *   - api()   HTTP wrapper (with mock fetch)
 *   - poll()  polling loop (with mocked fetcher)
 *   - escapeHtml()  XSS prevention
 *   - formatScore() score display formatting
 */

import assert from 'node:assert/strict';
import { afterEach, describe, it, mock } from 'node:test';

// ---------------------------------------------------------------------------
// Module-level mock: replace global fetch before importing utils
// We keep a reference so each test can install its own mock.
// ---------------------------------------------------------------------------

/** @type {((input: RequestInfo|URL, init?: RequestInit) => Promise<Response>) | null} */
let mockFetchImpl = null;
const originalFetch = globalThis.fetch;

mock.method(globalThis, 'fetch', (input, init) => {
  if (!mockFetchImpl) {
    throw new Error('No mock fetch installed — call setMockFetch in your test');
  }
  return mockFetchImpl(input, init);
});

/**
 * Install a mock fetch implementation for the next call.
 * @param {((input: RequestInfo|URL, init?: RequestInit) => Promise<Response>)} impl
 */
function setMockFetch(impl) {
  mockFetchImpl = impl;
}

// ---------------------------------------------------------------------------
// Import utils AFTER mocking fetch (ESM hoisting — module scope runs once)
// ---------------------------------------------------------------------------

import { api, poll, escapeHtml, formatScore } from './utils.js';

// ===========================================================================
// escapeHtml
// ===========================================================================

describe('escapeHtml', () => {
  it('escapes & < > " \' characters', () => {
    assert.equal(escapeHtml('&<>"\''), '&amp;&lt;&gt;&quot;&#39;');
  });

  it('returns empty string unchanged', () => {
    assert.equal(escapeHtml(''), '');
  });

  it('passes safe string through unchanged', () => {
    assert.equal(escapeHtml('hello world'), 'hello world');
  });

  it('escapes mixed content', () => {
    const input = '<script>alert("xss")</script>';
    const expected = '&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;';
    assert.equal(escapeHtml(input), expected);
  });

  it('handles null/undefined gracefully', () => {
    assert.equal(escapeHtml(null), '');
    assert.equal(escapeHtml(undefined), '');
  });
});

// ===========================================================================
// formatScore
// ===========================================================================

describe('formatScore', () => {
  it('formats integer score with one decimal', () => {
    assert.equal(formatScore(85), '85.0');
  });

  it('formats decimal score with one decimal', () => {
    assert.equal(formatScore(85.456), '85.5');
  });

  it('shows 100 as 100.0', () => {
    assert.equal(formatScore(100), '100.0');
  });

  it('returns em-dash for null', () => {
    assert.equal(formatScore(null), '—');
  });

  it('returns em-dash for undefined', () => {
    assert.equal(formatScore(undefined), '—');
  });

  it('truncates long decimals to one digit', () => {
    assert.equal(formatScore(33.3333), '33.3');
  });

  it('rounds up correctly', () => {
    assert.equal(formatScore(99.99), '100.0');
  });
});

// ===========================================================================
// api() — HTTP wrapper
// ===========================================================================

describe('api', () => {
  afterEach(() => {
    mockFetchImpl = null;
  });

  it('sends GET to correct path', async () => {
    setMockFetch(async (input) => {
      assert.equal(input.toString(), '/api/runs');
      return new Response(JSON.stringify([{ id: 1 }]), { status: 200 });
    });
    const data = await api('/runs');
    assert.deepEqual(data, [{ id: 1 }]);
  });

  it('sends POST with JSON body', async () => {
    setMockFetch(async (input, init) => {
      assert.equal(input.toString(), '/api/runs');
      assert.equal(init?.method, 'POST');
      assert.equal(init?.headers?.['Content-Type'], 'application/json');
      assert.equal(init?.body, JSON.stringify({ desired_output: 'test' }));
      return new Response(JSON.stringify({ id: 1 }), { status: 201 });
    });
    const data = await api('/runs', {
      method: 'POST',
      body: JSON.stringify({ desired_output: 'test' }),
    });
    assert.equal(data.id, 1);
  });

  it('uses custom baseUrl when provided', async () => {
    setMockFetch(async (input) => {
      assert.equal(input.toString(), 'http://localhost:9999/api/runs');
      return new Response(JSON.stringify([]), { status: 200 });
    });
    await api('/runs', { baseUrl: 'http://localhost:9999' });
  });

  it('throws on 404 with status in message', async () => {
    setMockFetch(async () => {
      return new Response(JSON.stringify({ detail: 'Not found' }), {
        status: 404,
      });
    });
    await assert.rejects(
      () => api('/runs/999'),
      (err) => {
        assert.ok(err instanceof Error);
        assert.ok(err.message.includes('404'));
        return true;
      },
    );
  });

  it('throws on 500 with status in message', async () => {
    setMockFetch(async () => {
      return new Response(JSON.stringify({ detail: 'Server error' }), {
        status: 500,
      });
    });
    await assert.rejects(
      () => api('/runs/999/start'),
      (err) => {
        assert.ok(err instanceof Error);
        assert.ok(err.message.includes('500'));
        return true;
      },
    );
  });
});

// ===========================================================================
// poll() — polling loop
// ===========================================================================

describe('poll', () => {
  it('calls onUpdate with fetcher result on each tick', async () => {
    let callCount = 0;
    const results = [
      { status: 'running', best_score: null },
      { status: 'running', best_score: 50 },
      { status: 'completed', best_score: 85 },
    ];

    const fetcher = mock.fn(async () => {
      const r = results[callCount];
      callCount += 1;
      return r;
    });

    const updates = [];
    const onUpdate = mock.fn((data) => { updates.push(data); });
    const onStop = mock.fn((data) => data.status === 'completed');

    const cancel = poll(fetcher, onUpdate, onStop, 10);

    // Wait for polling to complete
    await new Promise((r) => setTimeout(r, 100));

    assert.ok(fetcher.mock.calls.length >= 3, 'fetcher should have been called at least 3 times');
    assert.equal(onUpdate.mock.calls.length, fetcher.mock.calls.length);
    assert.equal(updates[updates.length - 1].status, 'completed');

    cancel(); // clean up in case it hasn't stopped
  });

  it('returns cancel function that stops polling', async () => {
    let callCount = 0;
    const fetcher = mock.fn(async () => {
      callCount += 1;
      return { status: 'running' };
    });

    const cancel = poll(fetcher, () => {}, () => false, 10);

    // Cancel after a short delay
    await new Promise((r) => setTimeout(r, 30));
    const countBefore = callCount;
    cancel();
    await new Promise((r) => setTimeout(r, 50));

    assert.equal(callCount, countBefore, 'fetcher should not be called after cancel');
  });

  it('does not call onUpdate after cancel', async () => {
    let callCount = 0;
    const fetcher = mock.fn(async () => {
      callCount += 1;
      return { status: 'running' };
    });

    const updates = [];
    const cancel = poll(
      fetcher,
      (d) => { updates.push(d); },
      () => false,
      10,
    );

    await new Promise((r) => setTimeout(r, 30));
    cancel();
    await new Promise((r) => setTimeout(r, 50));

    const updateCountAfterCancel = updates.length;
    assert.ok(updateCountAfterCancel > 0, 'should have had some updates');

    // After a delay, no more updates should arrive
    const countAfter = updates.length;
    await new Promise((r) => setTimeout(r, 80));
    assert.equal(updates.length, countAfter, 'no updates after cancel');
  });

  it('handles fetcher errors gracefully (continues polling)', async () => {
    let attempts = 0;
    const fetcher = mock.fn(async () => {
      attempts += 1;
      if (attempts === 1) throw new Error('net error');
      return { status: 'completed' };
    });

    const updates = [];
    const cancel = poll(fetcher, (d) => { updates.push(d); }, (d) => d.status === 'completed', 10);

    await new Promise((r) => setTimeout(r, 100));
    cancel();

    assert.ok(attempts >= 2, 'fetcher should retry after error');
    assert.equal(updates[updates.length - 1]?.status, 'completed');
  });
});