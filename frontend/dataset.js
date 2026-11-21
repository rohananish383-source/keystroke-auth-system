/**
 * KeyDynamics — Session Data Collector & Store (dataset.js)
 *
 * Responsibilities:
 *  - Manage named user sessions and accumulate keystroke samples
 *  - Compute live stats: avg dwell, avg flight, WPM, error rate
 *  - Provide JSON + CSV export functionality
 *  - Persist sessions to localStorage between page reloads
 */

'use strict';

/* ─────────────────────────────────────────────
   Constants
───────────────────────────────────────────── */
const STORAGE_KEY   = 'kdas_sessions_v2';
const MAX_SESSIONS  = 200;      // safeguard for localStorage bloat

/* ─────────────────────────────────────────────
   DataStore class
───────────────────────────────────────────── */
export class DataStore {
  constructor() {
    /** Map<userId, Session[]> */
    this.sessions = this._load();
    /** Currently-active session being recorded */
    this.active   = null;
  }

  /* ── Session lifecycle ─────────────────────── */

  /**
   * Begin a new recording session.
   * @param {string} userId   - Unique user identifier
   * @param {'fixed'|'free'} mode
   * @param {string|null} phrase - The benchmark phrase (fixed mode) or null
   * @returns {Session}
   */
  startSession(userId, mode, phrase = null) {
    if (!userId) throw new Error('userId is required');
    const session = {
      id:          `${userId}_${Date.now()}`,
      user_id:     userId,
      mode,
      phrase,
      start_time:  Date.now(),
      end_time:    null,
      keystrokes:  [],
      stats:       null,   // computed on close
      metadata:    { browser: navigator.userAgent.slice(0, 80) },
    };
    this.active = session;
    return session;
  }

  /**
   * Append a keystroke object (from CaptureEngine.onKeystroke) to active session.
   * @param {Object} ks - Keystroke record
   */
  pushKeystroke(ks) {
    if (!this.active) throw new Error('No active session. Call startSession() first.');
    this.active.keystrokes.push(ks);
  }

  /**
   * Finalise the active session; compute stats and persist.
   * @returns {Session}
   */
  endSession() {
    if (!this.active) throw new Error('No active session.');
    const s = this.active;
    s.end_time = Date.now();
    s.stats    = computeStats(s.keystrokes, s.start_time, s.end_time);

    if (!this.sessions.has(s.user_id)) {
      this.sessions.set(s.user_id, []);
    }
    const arr = this.sessions.get(s.user_id);
    arr.push(s);
    // Trim oldest if over limit
    if (arr.length > MAX_SESSIONS) arr.splice(0, arr.length - MAX_SESSIONS);

    this._persist();
    this.active = null;
    return s;
  }

  /** Abort active session without saving. */
  cancelSession() {
    this.active = null;
  }

  /* ── Query helpers ─────────────────────────── */

  /** Return all sessions for a user. */
  getSessionsByUser(userId) {
    return this.sessions.get(userId) ?? [];
  }

  /** Return every session across all users as a flat array. */
  getAllSessions() {
    const all = [];
    for (const arr of this.sessions.values()) all.push(...arr);
    return all;
  }

  /** List all user IDs that have at least one session. */
  getUserIds() {
    return [...this.sessions.keys()];
  }

  /** Delete all sessions for a given user. */
  deleteUser(userId) {
    this.sessions.delete(userId);
    this._persist();
  }

  /** Wipe everything. */
  clearAll() {
    this.sessions.clear();
    this._persist();
  }

  /* ── Live stats (for active session display) ── */

  /**
   * Compute real-time stats from the currently active session's keystrokes.
   * @returns {LiveStats|null}
   */
  getLiveStats() {
    if (!this.active || this.active.keystrokes.length === 0) return null;
    const elapsed = (Date.now() - this.active.start_time) / 1000; // seconds
    return computeStats(this.active.keystrokes, this.active.start_time, Date.now(), elapsed);
  }

  /* ── Export utilities ───────────────────────── */

  /**
   * Export sessions for a given user (or all users) as a JSON string.
   * @param {string|null} userId - null → export all
   * @returns {string} JSON string
   */
  exportJSON(userId = null) {
    const data = userId ? this.getSessionsByUser(userId) : this.getAllSessions();
    return JSON.stringify({ kdas_version: '1.0', exported_at: new Date().toISOString(), sessions: data }, null, 2);
  }

  /**
   * Export summary stats as CSV.
   * @param {string|null} userId
   * @returns {string} CSV string
   */
  exportCSV(userId = null) {
    const sessions = userId ? this.getSessionsByUser(userId) : this.getAllSessions();
    if (sessions.length === 0) return '';

    const headers = [
      'session_id', 'user_id', 'mode', 'start_time', 'duration_s',
      'keystroke_count', 'avg_dwell_ms', 'std_dwell_ms',
      'avg_flight_ms', 'std_flight_ms', 'wpm', 'error_rate_pct',
    ];

    const rows = sessions.map(s => {
      const st = s.stats ?? {};
      return [
        s.id, s.user_id, s.mode,
        new Date(s.start_time).toISOString(),
        ((s.end_time - s.start_time) / 1000).toFixed(2),
        st.keystroke_count  ?? '',
        st.avg_dwell_ms     ?? '',
        st.std_dwell_ms     ?? '',
        st.avg_flight_ms    ?? '',
        st.std_flight_ms    ?? '',
        st.wpm              ?? '',
        st.error_rate_pct   ?? '',
      ].map(v => `"${String(v).replace(/"/g, '""')}"`).join(',');
    });

    return [headers.join(','), ...rows].join('\n');
  }

  /**
   * Trigger a browser download of JSON export.
   * @param {string|null} userId
   */
  downloadJSON(userId = null) {
    const blob  = new Blob([this.exportJSON(userId)], { type: 'application/json' });
    const label = userId ? `kdas_${userId}` : 'kdas_all_users';
    _triggerDownload(blob, `${label}_${_dateTag()}.json`);
  }

  /**
   * Trigger a browser download of CSV export.
   * @param {string|null} userId
   */
  downloadCSV(userId = null) {
    const blob  = new Blob([this.exportCSV(userId)], { type: 'text/csv' });
    const label = userId ? `kdas_${userId}` : 'kdas_all_users';
    _triggerDownload(blob, `${label}_${_dateTag()}.csv`);
  }

  /* ── Persistence ────────────────────────────── */

  _persist() {
    try {
      const obj = {};
      for (const [uid, arr] of this.sessions) {
        // Store only the last 50 sessions per user to conserve localStorage space
        obj[uid] = arr.slice(-50);
      }
      localStorage.setItem(STORAGE_KEY, JSON.stringify(obj));
    } catch {
      console.warn('[DataStore] localStorage write failed (quota exceeded?)');
    }
  }

  _load() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (!raw) return new Map();
      const obj = JSON.parse(raw);
      const map = new Map();
      for (const [uid, arr] of Object.entries(obj)) {
        if (Array.isArray(arr)) map.set(uid, arr);
      }
      return map;
    } catch {
      return new Map();
    }
  }
}

/* ─────────────────────────────────────────────
   Pure computation helpers
───────────────────────────────────────────── */

/**
 * Compute session statistics from a keystroke array.
 * @param {Object[]} keystrokes
 * @param {number}   startMs   - session start (ms epoch)
 * @param {number}   endMs     - session end (ms epoch)
 * @returns {Object} stats
 */
export function computeStats(keystrokes, startMs, endMs) {
  const totalKeys  = keystrokes.length;
  if (totalKeys === 0) return {
    keystroke_count: 0, avg_dwell_ms: 0, std_dwell_ms: 0,
    avg_flight_ms: 0,   std_flight_ms: 0, wpm: 0, error_rate_pct: 0,
  };

  const dwells  = keystrokes.map(k => k.dwell_ms).filter(v => v != null && isFinite(v));
  const flights = keystrokes.map(k => k.flight_ms).filter(v => v != null && isFinite(v));

  const errorKeys = keystrokes.filter(k => k.key_name === 'Backspace' || k.key_name === 'Delete').length;
  const durationMin = (endMs - startMs) / 60000;

  // Characters typed (excluding backspace/delete/modifiers)
  const charKeys = keystrokes.filter(k =>
    k.key_name.length === 1 || k.key_name === 'Space'
  ).length;

  const wpm = durationMin > 0 ? Math.round((charKeys / 5) / durationMin) : 0;

  return {
    keystroke_count:  totalKeys,
    avg_dwell_ms:     Number(_mean(dwells).toFixed(2)),
    std_dwell_ms:     Number(_std(dwells).toFixed(2)),
    avg_flight_ms:    flights.length ? Number(_mean(flights).toFixed(2)) : 0,
    std_flight_ms:    flights.length ? Number(_std(flights).toFixed(2))  : 0,
    wpm,
    error_rate_pct:   totalKeys > 0 ? Number(((errorKeys / totalKeys) * 100).toFixed(2)) : 0,
  };
}

/* ── Math utilities ────────────────────────── */

function _mean(arr) {
  if (!arr.length) return 0;
  return arr.reduce((a, b) => a + b, 0) / arr.length;
}

function _std(arr) {
  if (arr.length < 2) return 0;
  const m = _mean(arr);
  const variance = arr.reduce((acc, v) => acc + (v - m) ** 2, 0) / (arr.length - 1);
  return Math.sqrt(variance);
}

/* ── Download helper ───────────────────────── */

function _triggerDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a   = Object.assign(document.createElement('a'), {
    href: url, download: filename,
  });
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 5000);
}

function _dateTag() {
  return new Date().toISOString().slice(0, 10).replace(/-/g, '');
}
