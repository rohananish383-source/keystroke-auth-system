/**
 * tests/test_app_headers.mjs
 * ==========================
 * Node built-in test runner (node --test) for frontend/app.js
 *
 * Verifies that _req always sends:
 *   - Content-Type: application/json
 *   - Authorization: Bearer <token>   (when using _authPost / _authGet)
 *
 * Run: node --test tests/test_app_headers.mjs
 */

import { describe, it, before, after } from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

// ── Minimal DOM/localStorage stub needed by app.js ───────────────────────────
const store = {};
globalThis.localStorage = {
  getItem:    (k)    => store[k] ?? null,
  setItem:    (k, v) => { store[k] = v; },
  removeItem: (k)    => { delete store[k]; },
};

// ── Captured fetch calls ──────────────────────────────────────────────────────
let lastCall = null;

globalThis.fetch = async (url, opts = {}) => {
  lastCall = { url, opts };
  // Return a mock 200 OK response
  return {
    ok: true,
    status: 200,
    json: async () => ({ ok: true }),
  };
};

// ── Locate app.js relative to this file ──────────────────────────────────────
const __filename = fileURLToPath(import.meta.url);
const __dirname  = path.dirname(__filename);
const appPath    = path.resolve(__dirname, '..', 'frontend', 'app.js');

// We need to make app.js accessible to Node. It uses ES module syntax (export).
// Import it as a module.
const { API, AuthStore } = await import(appPath);

// Pre-seed a fake token so _authPost / _authGet can read it
AuthStore.save('fake-jwt-token', { username: 'tester', user_id: '123' }, false);

// ─────────────────────────────────────────────────────────────────────────────
// Tests
// ─────────────────────────────────────────────────────────────────────────────

describe('app.js _req header merging', () => {

  it('register sends Content-Type: application/json', async () => {
    lastCall = null;
    try { await API.register('user', 'Pass12345!'); } catch {}
    assert.ok(lastCall, 'fetch was not called');
    assert.equal(
      lastCall.opts.headers['Content-Type'],
      'application/json',
      'Content-Type missing from register request'
    );
  });

  it('login sends Content-Type: application/json', async () => {
    lastCall = null;
    try { await API.login('user', 'Pass12345!', []); } catch {}
    assert.ok(lastCall);
    assert.equal(lastCall.opts.headers['Content-Type'], 'application/json');
  });

  it('enroll sends both Content-Type and Authorization', async () => {
    lastCall = null;
    try { await API.enroll([[]], 'p1'); } catch {}
    assert.ok(lastCall, 'fetch was not called');
    const h = lastCall.opts.headers;
    assert.equal(h['Content-Type'], 'application/json',
      'Content-Type should be application/json');
    assert.equal(h['Authorization'], 'Bearer fake-jwt-token',
      'Authorization header should carry the Bearer token');
  });

  it('scoreSession sends both Content-Type and Authorization', async () => {
    lastCall = null;
    try { await API.scoreSession([]); } catch {}
    assert.ok(lastCall);
    const h = lastCall.opts.headers;
    assert.equal(h['Content-Type'], 'application/json');
    assert.equal(h['Authorization'], 'Bearer fake-jwt-token');
  });

  it('verifySession sends both Content-Type and Authorization (GET)', async () => {
    lastCall = null;
    try { await API.verifySession(); } catch {}
    assert.ok(lastCall);
    const h = lastCall.opts.headers;
    // GET requests still need Content-Type for consistency and Authorization
    assert.equal(h['Content-Type'], 'application/json');
    assert.equal(h['Authorization'], 'Bearer fake-jwt-token');
  });

  it('Authorization does NOT clobber Content-Type (regression)', async () => {
    // This is the original bug: spreading opts last overwrote the headers object.
    // Verify both keys coexist on the same request.
    lastCall = null;
    try { await API.logout(); } catch {}
    // logout is best-effort so fetch might swallow errors; check if called
    if (lastCall) {
      const h = lastCall.opts.headers;
      assert.equal(h['Content-Type'], 'application/json',
        'Content-Type clobbered when Authorization present');
      assert.equal(h['Authorization'], 'Bearer fake-jwt-token',
        'Authorization header missing');
    }
  });

  it('health check sends Content-Type (no auth needed)', async () => {
    lastCall = null;
    try { await API.health(); } catch {}
    assert.ok(lastCall);
    assert.equal(lastCall.opts.headers['Content-Type'], 'application/json');
  });

});
