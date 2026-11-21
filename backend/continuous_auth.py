"""
continuous_auth.py
==================
KeyDynamics — Continuous Authentication Engine

Implements the sliding-window trust scoring engine used during active
sessions.  After login, every new keystroke is added to a rolling buffer.
Every SCORE_INTERVAL seconds (default 10), the engine scores the last
WINDOW_SIZE keystrokes (default 50) against the enrolled user's model
and emits one of three states:

  allow            trust_score ≥ HIGH_THRESHOLD (0.65)
  re-authenticate  LOW_THRESHOLD ≤ trust_score < HIGH_THRESHOLD (0.35–0.65)
  lock             trust_score < LOW_THRESHOLD (0.35)

Trust scores are smoothed with an Exponential Moving Average (EMA)
to prevent false lockouts from momentary behavioural noise:
    new_score = EMA_ALPHA * prev_score + (1 - EMA_ALPHA) * raw_score

This module is framework-agnostic; main.py drives it over WebSocket.
"""

from __future__ import annotations

import time
import logging
from collections import deque
from pathlib import Path
from typing import Deque, Optional

import joblib
import numpy as np

from feature_extraction import extract_session_features, DIGRAPH_COLS

logger = logging.getLogger("kdas.continuous_auth")

# ─────────────────────────────────────────────────────────────────────────────
# Configuration constants
# ─────────────────────────────────────────────────────────────────────────────
WINDOW_SIZE     = 50        # keystrokes in the scoring window
SCORE_INTERVAL  = 10.0      # seconds between score evaluations
EMA_ALPHA       = 0.70      # EMA weight on previous score (smoothing)
HIGH_THRESHOLD  = 0.65      # allow  (trust ≥ 0.65)
LOW_THRESHOLD   = 0.35      # lock   (trust < 0.35)
INITIAL_TRUST   = 1.0       # trust at login start
MODELS_DIR      = Path(__file__).parent.parent / "models"


# ─────────────────────────────────────────────────────────────────────────────
# Model loader (cached per user)
# ─────────────────────────────────────────────────────────────────────────────
_model_cache: dict[str, object] = {}


def load_user_model(user_id: str) -> Optional[object]:
    """
    Load the best-trained joblib pipeline for *user_id*.
    Scans the models/ directory for a file matching
    ``<user_id>_*_pipeline.joblib``, prefers lowest EER (filename order
    is sufficient as the trainer already picks the best model).
    Returns None if no model exists (user not enrolled).
    """
    if user_id in _model_cache:
        return _model_cache[user_id]

    safe_uid = user_id.replace("/", "_").replace("\\", "_")
    candidates = sorted(MODELS_DIR.glob(f"{safe_uid}_*_pipeline.joblib"))
    if not candidates:
        logger.warning("[ContinuousAuth] No model found for user '%s'", user_id)
        return None

    model = joblib.load(candidates[0])
    _model_cache[user_id] = model
    logger.info("[ContinuousAuth] Loaded model '%s' for user '%s'",
                candidates[0].name, user_id)
    return model


def invalidate_model_cache(user_id: str) -> None:
    """Remove cached model for user (call after re-training)."""
    _model_cache.pop(user_id, None)


# ─────────────────────────────────────────────────────────────────────────────
# Feature extraction adapter
# ─────────────────────────────────────────────────────────────────────────────
# Feature column order must match what train_models.py used.
FEATURE_ORDER = [
    "avg_dwell_ms", "std_dwell_ms",
    "avg_flight_ms", "std_flight_ms",
    "wpm", "error_rate_pct", "keystroke_count",
    "speed_consistency", "rollover_rate", "dwell_flight_ratio",
] + DIGRAPH_COLS


def _keystrokes_to_feature_vector(keystrokes: list[dict]) -> Optional[np.ndarray]:
    """
    Convert a list of raw keystroke dicts (browser export format) to a
    1×N numpy array ready for model.predict_proba().

    Returns None if the session is too short to extract features.
    """
    session = {
        "keystrokes": keystrokes,
        "user_id": "live",
        "id": "live_window",
    }
    feat = extract_session_features(session)
    if feat is None:
        return None

    row = [feat.get(col) for col in FEATURE_ORDER]
    # Replace None with np.nan — the pipeline's SimpleImputer handles it
    row = [v if v is not None else np.nan for v in row]
    return np.array(row, dtype=float).reshape(1, -1)


# ─────────────────────────────────────────────────────────────────────────────
# Per-session continuous authentication state machine
# ─────────────────────────────────────────────────────────────────────────────
class ContinuousAuthSession:
    """
    Manages the live trust score for a single authenticated session.

    Usage
    -----
        session = ContinuousAuthSession(user_id="alice")
        ...
        result = session.push_keystroke(ks_dict)  # call per keystroke
        # result is None most of the time; non-None on scoring intervals
        if result:
            print(result)  # {'trust_score': 0.82, 'state': 'allow', ...}
    """

    def __init__(self, user_id: str):
        self.user_id         = user_id
        self.model           = load_user_model(user_id)
        self._buffer: Deque[dict] = deque(maxlen=WINDOW_SIZE)
        self._trust          = INITIAL_TRUST
        self._last_scored_ts = time.monotonic()
        self._score_count    = 0

    # ── Public API ─────────────────────────────────────────────────────────

    def push_keystroke(self, keystroke: dict) -> Optional[dict]:
        """
        Add one keystroke to the rolling buffer.

        Returns a scoring dict if a scoring interval has elapsed,
        otherwise returns None.

        Scoring dict schema:
            {
                "trust_score": float,   # EMA-smoothed [0, 1]
                "raw_score":   float,   # raw model output [0, 1]
                "state":       str,     # "allow" | "re-authenticate" | "lock"
                "window_size": int,     # keystrokes in current window
                "score_index": int,     # how many times we've scored
            }
        """
        self._buffer.append(keystroke)

        now = time.monotonic()
        if now - self._last_scored_ts >= SCORE_INTERVAL:
            self._last_scored_ts = now
            return self._score()
        return None

    def force_score(self) -> dict:
        """Immediately score the current buffer (used at login)."""
        return self._score()

    def get_state(self) -> dict:
        """Return current trust state without scoring."""
        return {
            "trust_score": round(self._trust, 4),
            "state":       self._classify(self._trust),
            "window_size": len(self._buffer),
            "score_index": self._score_count,
        }

    def reset(self) -> None:
        """Reset buffer and trust (e.g. after re-authentication succeeds)."""
        self._buffer.clear()
        self._trust = INITIAL_TRUST
        self._last_scored_ts = time.monotonic()
        self._score_count = 0

    # ── Internal ───────────────────────────────────────────────────────────

    def _score(self) -> dict:
        """Score the current window and update EMA trust."""
        keystrokes = list(self._buffer)
        raw_score  = self._run_model(keystrokes)

        if raw_score is None:
            # Not enough data — trust decays very slightly
            raw_score = max(self._trust - 0.05, 0.0)

        # EMA smoothing
        self._trust = EMA_ALPHA * self._trust + (1.0 - EMA_ALPHA) * raw_score
        self._trust = float(np.clip(self._trust, 0.0, 1.0))
        self._score_count += 1

        state  = self._classify(self._trust)
        result = {
            "trust_score": round(self._trust, 4),
            "raw_score":   round(raw_score, 4),
            "state":       state,
            "window_size": len(keystrokes),
            "score_index": self._score_count,
        }
        logger.debug("[ContinuousAuth] user=%s trust=%.3f raw=%.3f state=%s",
                     self.user_id, self._trust, raw_score, state)
        return result

    def _run_model(self, keystrokes: list[dict]) -> Optional[float]:
        """Run the per-user sklearn pipeline and return P(genuine)."""
        if self.model is None:
            return None
        if len(keystrokes) < 5:
            return None

        X = _keystrokes_to_feature_vector(keystrokes)
        if X is None:
            return None

        try:
            proba = self.model.predict_proba(X)
            return float(proba[0, 1])  # P(genuine)
        except Exception as exc:
            logger.error("[ContinuousAuth] Model error for '%s': %s",
                         self.user_id, exc)
            return None

    @staticmethod
    def _classify(trust: float) -> str:
        if trust >= HIGH_THRESHOLD:
            return "allow"
        if trust >= LOW_THRESHOLD:
            return "re-authenticate"
        return "lock"


# ─────────────────────────────────────────────────────────────────────────────
# Convenience: score a single batch (used at /login time)
# ─────────────────────────────────────────────────────────────────────────────
def score_login_keystrokes(user_id: str, keystrokes: list[dict]) -> dict:
    """
    Score a set of login keystrokes against the user's model.
    Used at the /login endpoint to provide an initial trust score.

    Returns the same schema as ContinuousAuthSession._score().
    """
    model = load_user_model(user_id)
    if model is None:
        return {
            "trust_score": 0.5,
            "raw_score":   0.5,
            "state":       "allow",
            "window_size": len(keystrokes),
            "score_index": 0,
            "enrolled":    False,
        }

    X = _keystrokes_to_feature_vector(keystrokes)
    if X is None:
        return {
            "trust_score": 0.5,
            "raw_score":   0.5,
            "state":       "allow",
            "window_size": len(keystrokes),
            "score_index": 0,
            "enrolled":    True,
        }

    try:
        proba      = model.predict_proba(X)
        raw_score  = float(proba[0, 1])
    except Exception as exc:
        logger.error("[ContinuousAuth] Login score error for '%s': %s", user_id, exc)
        raw_score = 0.5

    trust = float(np.clip(raw_score, 0.0, 1.0))
    state = ContinuousAuthSession._classify(trust)

    return {
        "trust_score": round(trust, 4),
        "raw_score":   round(raw_score, 4),
        "state":       state,
        "window_size": len(keystrokes),
        "score_index": 0,
        "enrolled":    True,
    }
