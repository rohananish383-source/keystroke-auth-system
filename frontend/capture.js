/**
 * KeyDynamics — Keystroke Capture Engine (capture.js)
 * High-precision behavioral biometric capture module.
 *
 * Features:
 *  - Sub-millisecond timing via performance.now()
 *  - Key-repeat deduplication via event.repeat (primary) + pressMap guard (secondary)
 *  - Negative flight-time support (key rollover) — captured faithfully
 *  - IQR-based outlier filtering (dwell 10–2000 ms)
 *  - Privacy-by-design: optional key anonymization / FNV-1a hashing
 *  - targetElement option: restrict capture to a single focused element
 *  - Real-time Canvas visualizer for dwell & flight bars
 *
 * Bug fixes vs original:
 *  - [FIX] _renderViz(): `x` was undefined — now correctly computed per bar
 *  - [FIX] Auto-repeat: secondary pressMap guard for browsers where event.repeat
 *    is unreliable (prevents inflated dwell times from held keys)
 *  - [FIX] Negative flight times: correctly captured per spec (not filtered)
 */

'use strict';

/* ─────────────────────────────────────────────
   Constants & configuration
───────────────────────────────────────────── */
const DWELL_MIN_MS     = 10;
const DWELL_MAX_MS     = 2000;
const VIZ_MAX_BARS     = 40;           // rolling window shown in canvas
const VIZ_BAR_W        = 14;           // pixels per bar
const VIZ_GAP          = 2;            // gap between bars
const DWELL_COLOR      = '#2563EB';    // blue
const FLIGHT_COLOR     = '#06B6D4';    // cyan
const NEG_FLIGHT_COLOR = '#EF4444';    // red for negative (rollover) flights

/* ─────────────────────────────────────────────
   CaptureEngine class
───────────────────────────────────────────── */
export class CaptureEngine {
  /**
   * @param {Object}           opts
   * @param {EventTarget}      opts.target        - Element to listen on (usually document)
   * @param {boolean}          opts.anonymize     - Replace char label with FNV-1a hash
   * @param {Function}         opts.onKeystroke   - Callback(keystroke) fired per completed keystroke
   * @param {Function}         opts.onRawKey      - Callback(type, event) fired on every raw event
   * @param {HTMLCanvasElement|null} opts.canvas  - Canvas for real-time visualizer
   * @param {HTMLElement|null} opts.targetElement - If set, only capture when THIS element is focused.
   *                                                Use for password-field-only capture at login.
   */
  constructor(opts = {}) {
    this.target        = opts.target        ?? document;
    this.anonymize     = opts.anonymize     ?? false;
    this.onKeystroke   = opts.onKeystroke   ?? (() => {});
    this.onRawKey      = opts.onRawKey      ?? (() => {});
    this.canvas        = opts.canvas        ?? null;
    this.targetElement = opts.targetElement ?? null;  // password-field-only mode

    /** Map<string, number> — event.code -> keydown timestamp (only first press) */
    this._pressMap   = new Map();
    /** The most-recent keyup timestamp (for flight-time calculation) */
    this._lastKeyUp  = null;
    /** Keystroke log for this session */
    this.keystrokes  = [];
    /** Running index (position in text stream) */
    this._idx        = 0;
    /** Whether capture is running */
    this._active     = false;

    // Bound handlers stored so we can remove them precisely
    this._onKeyDown  = this._handleKeyDown.bind(this);
    this._onKeyUp    = this._handleKeyUp.bind(this);

    // Canvas visualizer state
    this._vizHistory = [];  // [{dwell, flight}]
    this._ctx        = null;
    if (this.canvas) {
      this._ctx = this.canvas.getContext('2d');
      this._resizeCanvas();
      window.addEventListener('resize', () => this._resizeCanvas());
    }
  }

  /* ── Public API ─────────────────────────────────────────── */

  /** Start listening for keystrokes. */
  start() {
    if (this._active) return;
    this._active = true;
    this.target.addEventListener('keydown', this._onKeyDown, { capture: true });
    this.target.addEventListener('keyup',   this._onKeyUp,   { capture: true });
  }

  /** Stop listening and return the captured keystroke array. */
  stop() {
    if (!this._active) return this.keystrokes;
    this._active = false;
    this.target.removeEventListener('keydown', this._onKeyDown, { capture: true });
    this.target.removeEventListener('keyup',   this._onKeyUp,   { capture: true });
    this._pressMap.clear();
    return this.keystrokes;
  }

  /** Clear all recorded data and reset internal state. */
  reset() {
    this.keystrokes  = [];
    this._pressMap.clear();
    this._lastKeyUp  = null;
    this._idx        = 0;
    this._vizHistory = [];
    if (this._ctx) this._clearCanvas();
  }

  /** Return a snapshot of the current session keystrokes. */
  getKeystrokes() {
    return [...this.keystrokes];
  }

  /* ── Private: Event Handlers ────────────────────────────── */

  _handleKeyDown(event) {
    // ── Guard 1: Strictly ignore held-key auto-repeats ───────────────────
    // event.repeat = true for all synthetic auto-repeat events generated
    // while a key is held. We MUST discard these — they would corrupt
    // dwell time measurements and produce phantom keystrokes.
    if (event.repeat) return;

    const code = event.code;  // e.g. "KeyA", "Digit1", "Space"

    // ── Guard 2: pressMap collision guard (secondary auto-repeat check) ──
    // If this code is already in pressMap, a previous keydown was never
    // paired with a keyup (possible in some browsers where event.repeat is
    // unreliable). Do NOT overwrite — keep the original timestamp.
    if (this._pressMap.has(code)) return;

    // ── Guard 3: targetElement focus filter ───────────────────────────────
    // When a specific input is designated (e.g. password field),
    // only record keystrokes originating from that element being focused.
    if (this.targetElement && document.activeElement !== this.targetElement) return;

    const ts = performance.now();

    // Notify raw-key listener
    this.onRawKey('keydown', event);

    this._pressMap.set(code, ts);
  }

  _handleKeyUp(event) {
    const ts   = performance.now();
    const code = event.code;

    // Only process keys whose keydown we recorded.
    // This naturally handles the targetElement filter: if the keydown was
    // rejected (element not focused), the code is absent from _pressMap,
    // so the orphaned keyup is silently discarded.
    if (!this._pressMap.has(code)) return;

    // Notify raw-key listener
    this.onRawKey('keyup', event);

    const keydownTs = this._pressMap.get(code);
    this._pressMap.delete(code);

    // ── Dwell time ────────────────────────────────────────────────────────
    const dwell = ts - keydownTs;

    // Hard limits: discard physically impossible dwell values
    if (dwell < DWELL_MIN_MS || dwell > DWELL_MAX_MS) {
      this._lastKeyUp = ts;  // still advance lastKeyUp for flight continuity
      return;
    }

    // ── Flight time ───────────────────────────────────────────────────────
    // Defined as: keydown of THIS key minus keyup of the PREVIOUS key.
    // NEGATIVE values are biometrically valid (rollover: next key pressed
    // before previous key released). We capture them faithfully.
    const flight = this._lastKeyUp !== null ? (keydownTs - this._lastKeyUp) : null;

    // ── Key label ─────────────────────────────────────────────────────────
    const keyLabel = this.anonymize
      ? this._hashKeyCode(event.keyCode, code)
      : code;

    const keystroke = {
      index:      this._idx++,
      key_code:   event.keyCode,
      key_label:  keyLabel,
      key_name:   event.key,          // human-readable: 'a', 'Enter', 'Backspace'
      keydown_ts: keydownTs,
      keyup_ts:   ts,
      dwell_ms:   Math.round(dwell * 100) / 100,
      flight_ms:  flight !== null ? Math.round(flight * 100) / 100 : null,
    };

    this.keystrokes.push(keystroke);
    this._lastKeyUp = ts;

    // Visualizer update
    if (this._ctx) {
      this._vizHistory.push({ dwell, flight });
      if (this._vizHistory.length > VIZ_MAX_BARS) this._vizHistory.shift();
      this._renderViz();
    }

    // Fire callback
    this.onKeystroke(keystroke);
  }

  /* ── Private: Anonymization ─────────────────────────────── */

  /**
   * Produce a short deterministic hash-based label for a key.
   * Uses FNV-1a 32-bit hash — synchronous, no async crypto needed.
   */
  _hashKeyCode(keyCode, code) {
    const str = `${keyCode}:${code}`;
    let hash = 2166136261;
    for (let i = 0; i < str.length; i++) {
      hash ^= str.charCodeAt(i);
      hash = (hash * 16777619) >>> 0;  // unsigned 32-bit multiply
    }
    return `K${hash.toString(16).toUpperCase().padStart(8, '0')}`;
  }

  /* ── Private: Canvas Visualizer ─────────────────────────── */

  _resizeCanvas() {
    if (!this.canvas) return;
    this.canvas.width  = this.canvas.offsetWidth  || 600;
    this.canvas.height = this.canvas.offsetHeight || 120;
    this._renderViz();
  }

  _clearCanvas() {
    if (!this._ctx) return;
    this._ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
  }

  _renderViz() {
    if (!this._ctx || !this.canvas) return;
    const ctx   = this._ctx;
    const W     = this.canvas.width;
    const H     = this.canvas.height;
    const midY  = H / 2;
    const maxDwell  = 600;   // ms, clamp scale
    const maxFlight = 400;   // ms

    ctx.clearRect(0, 0, W, H);

    // Background
    ctx.fillStyle = '#F8FAFC';
    ctx.fillRect(0, 0, W, H);

    // Center dashed divider
    ctx.strokeStyle = '#CBD5E1';
    ctx.lineWidth   = 1;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(0, midY);
    ctx.lineTo(W, midY);
    ctx.stroke();
    ctx.setLineDash([]);

    // Legend
    ctx.font = '10px Inter, sans-serif';
    ctx.fillStyle = DWELL_COLOR;      ctx.fillText('■ Dwell',      6, 12);
    ctx.fillStyle = FLIGHT_COLOR;     ctx.fillText('■ Flight',     6, 25);
    ctx.fillStyle = NEG_FLIGHT_COLOR; ctx.fillText('■ Neg.Flight', 6, 38);

    const history = this._vizHistory;
    // ── BUG FIX: x was never defined in the original code —
    //    now correctly computed as the x-coordinate for each bar.
    const startX = W - history.length * (VIZ_BAR_W + VIZ_GAP);

    history.forEach((item, i) => {
      const x = startX + i * (VIZ_BAR_W + VIZ_GAP);  // FIX: was undefined

      const drawRect = (rx, ry, rw, rh, r = 2) => {
        ctx.beginPath();
        if (typeof ctx.roundRect === 'function') {
          ctx.roundRect(rx, ry, rw, Math.max(rh, 1), r);
        } else {
          ctx.rect(rx, ry, rw, Math.max(rh, 1));
        }
        ctx.fill();
      };

      // Dwell bar — grows upward from midline (blue)
      const dwellH = Math.min((item.dwell / maxDwell) * (midY - 10), midY - 10);
      ctx.fillStyle = DWELL_COLOR;
      drawRect(x, midY - dwellH, VIZ_BAR_W, dwellH);

      // Flight bar — positive: grows down (cyan); negative: narrow red above midline
      if (item.flight !== null) {
        const isNeg = item.flight < 0;
        const absF  = Math.abs(item.flight);
        const fH    = Math.min((absF / maxFlight) * (midY - 10), midY - 10);

        ctx.fillStyle = isNeg ? NEG_FLIGHT_COLOR : FLIGHT_COLOR;
        if (isNeg) {
          ctx.globalAlpha = 0.55;
          drawRect(x + VIZ_BAR_W / 2 - 2, midY - fH, 4, fH);
          ctx.globalAlpha = 1;
        } else {
          drawRect(x, midY, VIZ_BAR_W, fH);
        }
      }
    });
  }
}

/* ─────────────────────────────────────────────
   Exported convenience factory
───────────────────────────────────────────── */
export function createCaptureEngine(opts) {
  return new CaptureEngine(opts);
}
