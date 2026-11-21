/**
 * app.js — KeyDynamics Frontend API Connector
 * ============================================
 * Centralised module for all communication with the KDAS FastAPI backend.
 *
 * Exports:
 *   API           — REST methods (register, login, enroll, score, verify)
 *   WsAuthClient  — WebSocket continuous-auth client with reconnect
 *   AuthStore     — localStorage-backed JWT / user state
 */

'use strict';

// ─── Configuration ───────────────────────────────────────────────────────────
const BASE_URL = window.location.origin;
const WS_BASE = `${window.location.protocol === 'https:' ? 'wss:' : 'ws:'}//${window.location.host}`;

// ─── Auth Store (localStorage) ───────────────────────────────────────────────
export const AuthStore = {
  KEY_TOKEN:    'kdas_token',
  KEY_USER:     'kdas_user',
  KEY_ENROLLED: 'kdas_enrolled',

  save(token, user, enrolled) {
    localStorage.setItem(this.KEY_TOKEN,    token);
    localStorage.setItem(this.KEY_USER,     JSON.stringify(user));
    localStorage.setItem(this.KEY_ENROLLED, enrolled ? '1' : '0');
  },

  getToken()    { return localStorage.getItem(this.KEY_TOKEN); },
  getUser()     { const u = localStorage.getItem(this.KEY_USER); return u ? JSON.parse(u) : null; },
  isEnrolled()  { return localStorage.getItem(this.KEY_ENROLLED) === '1'; },
  isLoggedIn()  { return !!this.getToken(); },

  clear() {
    localStorage.removeItem(this.KEY_TOKEN);
    localStorage.removeItem(this.KEY_USER);
    localStorage.removeItem(this.KEY_ENROLLED);
  },
};

// ─── REST API ────────────────────────────────────────────────────────────────
export const API = {
  /**
   * POST /register
   * @param {string} username
   * @param {string} password
   * @returns {Promise<{user_id, username, message}>}
   */
  async register(username, password) {
    return _post('/register', { username, password });
  },

  /**
   * POST /login
   * Sends password + keystroke timing array to the backend.
   * Returns JWT + initial trust score.
   * @param {string} username
   * @param {string} password
   * @param {Array}  keystrokes - array of keystroke objects from CaptureEngine
   */
  async login(username, password, keystrokes = []) {
    return _post('/login', { username, password, keystrokes });
  },

  /**
   * POST /enroll
   * @param {Array<Array>} samples  - Array of keystroke sessions
   * @param {string|null}  phraseId - Optional phrase identifier
   */
  async enroll(samples, phraseId = null) {
    return _authPost('/enroll', { samples, phrase_id: phraseId });
  },

  /**
   * GET /enroll/status
   */
  async enrollStatus() {
    return _authGet('/enroll/status');
  },

  /**
   * GET /session/verify — check if current token is still valid
   */
  async verifySession() {
    return _authGet('/session/verify');
  },

  /**
   * POST /session/score — polling endpoint for continuous auth
   * @param {Array} keystrokes
   */
  async scoreSession(keystrokes) {
    return _authPost('/session/score', { keystrokes });
  },

  /**
   * GET /health
   */
  async health() {
    return _get('/health');
  },

  /**
   * POST /logout — invalidate the current session on the server
   */
  async logout() {
    try {
      await _authPost('/logout', {});
    } catch (_) { /* best-effort */ }
  },
};

// ─── WebSocket Client ─────────────────────────────────────────────────────────
export class WsAuthClient {
  /**
   * @param {function} onScore  - Called with {trust_score, state, ...} on each score event
   * @param {function} onError  - Called with error message string
   * @param {function} onClose  - Called when connection closes
   */
  constructor({ onScore = () => {}, onError = () => {}, onClose = () => {} } = {}) {
    this._onScore = onScore;
    this._onError = onError;
    this._onClose = onClose;
    this._ws      = null;
    this._token   = null;
    this._pingInterval = null;
    this._reconnectTimer = null;
    this._closed  = false;
  }

  /** Connect using the current AuthStore token. */
  connect() {
    this._token  = AuthStore.getToken();
    if (!this._token) { this._onError('No auth token'); return; }
    this._closed = false;
    this._openWs();
  }

  /** Send a single keystroke to the server. */
  sendKeystroke(ks) {
    this._send({ type: 'keystroke', data: {
      key_name:   ks.key_name,
      dwell_ms:   ks.dwell_ms,
      flight_ms:  ks.flight_ms,
      keydown_ts: ks.keydown_ts,
    }});
  }

  /** Request an immediate score (force_score). */
  requestScore() {
    this._send({ type: 'force_score' });
  }

  /** Close the WebSocket permanently. */
  disconnect() {
    this._closed = true;
    clearInterval(this._pingInterval);
    clearTimeout(this._reconnectTimer);
    if (this._ws) { this._ws.close(); this._ws = null; }
  }

  _openWs() {
    if (this._closed) return;
    try {
      this._ws = new WebSocket(`${WS_BASE}/ws/session/${this._token}`);
    } catch (e) {
      this._onError('WebSocket open failed: ' + e.message);
      return;
    }

    this._ws.onopen = () => {
      // Keep-alive ping every 25s
      this._pingInterval = setInterval(() => this._send({ type: 'ping' }), 25_000);
    };

    this._ws.onmessage = (evt) => {
      try {
        const msg = JSON.parse(evt.data);
        if (msg.type === 'score') {
          this._onScore(msg);
        } else if (msg.type === 'error') {
          this._onError(msg.detail);
        }
      } catch (_) { /* ignore malformed */ }
    };

    this._ws.onerror = () => {
      this._onError('WebSocket error');
    };

    this._ws.onclose = () => {
      clearInterval(this._pingInterval);
      this._onClose();
      // Auto-reconnect after 3s unless explicitly disconnected
      if (!this._closed) {
        this._reconnectTimer = setTimeout(() => this._openWs(), 3000);
      }
    };
  }

  _send(obj) {
    if (this._ws && this._ws.readyState === WebSocket.OPEN) {
      this._ws.send(JSON.stringify(obj));
    }
  }
}

// ─── Internal helpers ────────────────────────────────────────────────────────
async function _req(path, opts = {}) {
  // Destructure so caller-supplied headers merge WITH Content-Type, not replace it
  const { headers: callerHeaders = {}, ...rest } = opts;
  const res = await fetch(`${BASE_URL}${path}`, {
    ...rest,
    headers: { 'Content-Type': 'application/json', ...callerHeaders },
  });
  const data = await res.json().catch(() => ({ detail: res.statusText }));
  if (!res.ok) {
    const msg = data?.detail ?? `HTTP ${res.status}`;
    throw new Error(Array.isArray(msg) ? msg.map(e => e.msg).join('; ') : String(msg));
  }
  return data;
}

async function _get(path) {
  return _req(path, { method: 'GET' });
}

async function _post(path, body) {
  return _req(path, { method: 'POST', body: JSON.stringify(body) });
}

async function _authGet(path) {
  const token = AuthStore.getToken();
  if (!token) throw new Error('Not authenticated');
  return _req(path, { method: 'GET', headers: { Authorization: `Bearer ${token}` } });
}

async function _authPost(path, body) {
  const token = AuthStore.getToken();
  if (!token) throw new Error('Not authenticated');
  return _req(path, {
    method: 'POST',
    body: JSON.stringify(body),
    headers: { Authorization: `Bearer ${token}` },
  });
}
