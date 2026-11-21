"""
tests/test_replay_attack.py
============================
KeyDynamics KDAS — Security Test: Replay Attack Simulation

This script simulates a "replay attack" — an adversary who has captured
a legitimate user's keystroke timing array and attempts to replay it
verbatim to impersonate that user.

Attack Model
------------
  1. Alice enrolls her typing pattern normally.
  2. Eve intercepts one of Alice's login keystroke arrays (the attacker
     now has an exact copy of the timing data).
  3. Eve replays that *identical* array to the /session/score endpoint,
     claiming to be Alice.
  4. Over multiple replays, Eve also adds random jitter to the timing
     to simulate a "perturbed replay" attack.

Expected behavior
-----------------
  - A naive system (no biometric check) would score 100% on replay.
  - A properly trained biometric system should produce *varied* trust
    scores and ideally flag the replayed pattern, because:
      a) Replayed arrays lack the continuous distributional variation
         of live typing (all dwells identical, spacing identical).
      b) A real user would show natural drift between sessions.
  - The continuous auth EMA smoothing provides a further defence:
    even if a single window scores high, repeated identical inputs
    should trigger re-authentication via the stateful window.

This script:
  - Generates a synthetic "genuine" profile for a victim user.
  - Generates a synthetic "replay" profile (copy of genuine).
  - Scores both against a trained sklearn pipeline.
  - Reports the score distributions and a detection summary.
  - Can optionally be run as a pytest test via --run-replay flag.

Usage (standalone)
------------------
  python tests/test_replay_attack.py
  python tests/test_replay_attack.py --verbose
  python tests/test_replay_attack.py --output replay_results.json
"""

from __future__ import annotations

import argparse
import json
import sys
import statistics
from pathlib import Path
from typing import Optional

import numpy as np

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from feature_extraction import extract_session_features, DIGRAPH_COLS
from continuous_auth import _keystrokes_to_feature_vector

# ─────────────────────────────────────────────────────────────────────────────
# Synthetic profile generator
# ─────────────────────────────────────────────────────────────────────────────

FEATURE_ORDER = [
    "avg_dwell_ms", "std_dwell_ms",
    "avg_flight_ms", "std_flight_ms",
    "wpm", "error_rate_pct", "keystroke_count",
    "speed_consistency", "rollover_rate", "dwell_flight_ratio",
] + DIGRAPH_COLS


def _gen_keystroke_session(
    phrase:         str,
    dwell_mean:     float = 80.0,
    dwell_std:      float = 12.0,
    flight_mean:    float = 110.0,
    flight_std:     float = 20.0,
    jitter_factor:  float = 0.0,
) -> list[dict]:
    """
    Generate a synthetic keystroke session for *phrase*.

    jitter_factor: 0.0 = exact replay, 1.0 = full natural variation.
    """
    ks  = []
    ts  = 1000.0
    prev_keyup: Optional[float] = None

    for ch in phrase:
        # Apply jitter to simulate attacker perturbation
        dwell  = max(15, np.random.normal(dwell_mean, dwell_std * jitter_factor + 1e-6))
        flight = max(-50, np.random.normal(flight_mean, flight_std * jitter_factor + 1e-6))

        actual_flight = (ts - prev_keyup) if prev_keyup is not None else None

        ks.append({
            "key_name":   ch,
            "dwell_ms":   float(dwell),
            "flight_ms":  float(actual_flight) if actual_flight is not None else float(flight),
            "keydown_ts": float(ts),
            "keyup_ts":   float(ts + dwell),
        })
        prev_keyup = ts + dwell
        ts += dwell + abs(float(flight))

    return ks


def _session_dict(keystrokes: list[dict], user_id: str = "victim") -> dict:
    ts_list = [k["keydown_ts"] for k in keystrokes]
    return {
        "id":         f"sim_{user_id}_{np.random.randint(1000)}",
        "user_id":    user_id,
        "keystrokes": keystrokes,
        "start_time": min(ts_list),
        "end_time":   max(ts_list),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Load trained model (best available for a given user_id pattern)
# ─────────────────────────────────────────────────────────────────────────────

def _load_any_model():
    """Load any available model from the models/ directory for demonstration."""
    models_dir = Path(__file__).parent.parent / "models"
    candidates = sorted(models_dir.glob("*_pipeline.joblib"))
    if not candidates:
        return None, None
    import joblib
    model = joblib.load(candidates[0])
    # Extract user_id from filename (format: <uid>_<algo>_pipeline.joblib)
    name = candidates[0].stem.replace("_pipeline", "")
    parts = name.rsplit("_", 2)
    user_id = "_".join(parts[:-2]) if len(parts) > 2 else parts[0]
    return model, user_id


# ─────────────────────────────────────────────────────────────────────────────
# Replay attack runner
# ─────────────────────────────────────────────────────────────────────────────

def run_replay_attack(
    phrase:         str   = "The quick brown fox jumps over the lazy dog.",
    n_genuine:      int   = 20,
    n_replay:       int   = 20,
    jitter_levels:  list  = None,
    verbose:        bool  = False,
) -> dict:
    """
    Run the full replay attack simulation.

    Returns a summary dict with score distributions for genuine vs replay.
    """
    if jitter_levels is None:
        jitter_levels = [0.0, 0.1, 0.25, 0.5, 1.0]

    model, model_uid = _load_any_model()
    if model is None:
        print("[REPLAY] No trained model found. Run train_models.py first.")
        print("[REPLAY] Running in feature-only mode (no model scoring).")

    # ── 1. Generate genuine sessions ────────────────────────────────────────
    genuine_sessions = [
        _gen_keystroke_session(phrase, dwell_mean=80, dwell_std=12,
                               flight_mean=110, flight_std=20, jitter_factor=1.0)
        for _ in range(n_genuine)
    ]

    # ── 2. Capture one "stolen" session (the replay template) ───────────────
    stolen_session = _gen_keystroke_session(
        phrase, dwell_mean=80, dwell_std=12, flight_mean=110, flight_std=20, jitter_factor=1.0
    )

    # ── 3. Score genuine sessions ────────────────────────────────────────────
    genuine_scores = []
    for ks in genuine_sessions:
        X = _keystrokes_to_feature_vector(ks)
        if X is None or model is None:
            genuine_scores.append(None)
            continue
        try:
            proba = model.predict_proba(X)
            genuine_scores.append(float(proba[0, 1]))
        except Exception:
            genuine_scores.append(None)

    genuine_valid = [s for s in genuine_scores if s is not None]

    # ── 4. Score replay at multiple jitter levels ────────────────────────────
    replay_results = {}

    for jitter in jitter_levels:
        replay_scores = []
        for _ in range(n_replay):
            if jitter == 0.0:
                # Exact replay — reuse the stolen session with zero variance
                ks = [dict(k) for k in stolen_session]  # shallow copy
            else:
                # Perturbed replay — add small timing noise
                ks = [
                    {
                        **k,
                        "dwell_ms":  k["dwell_ms"]  + np.random.normal(0, 5 * jitter),
                        "flight_ms": (k["flight_ms"] + np.random.normal(0, 8 * jitter))
                                     if k["flight_ms"] is not None else None,
                    }
                    for k in stolen_session
                ]

            X = _keystrokes_to_feature_vector(ks)
            if X is None or model is None:
                replay_scores.append(None)
                continue
            try:
                proba = model.predict_proba(X)
                replay_scores.append(float(proba[0, 1]))
            except Exception:
                replay_scores.append(None)

        valid_replay = [s for s in replay_scores if s is not None]
        replay_results[str(jitter)] = {
            "scores":      valid_replay,
            "mean":        statistics.mean(valid_replay)   if valid_replay else None,
            "std":         statistics.stdev(valid_replay)  if len(valid_replay) > 1 else None,
            "max":         max(valid_replay)                if valid_replay else None,
            "n_scored":    len(valid_replay),
            # Fraction that exceed 0.5 (would be "accepted")
            "acceptance_rate": (
                sum(1 for s in valid_replay if s >= 0.5) / len(valid_replay)
            ) if valid_replay else None,
        }

    # ── 5. Build summary ────────────────────────────────────────────────────
    summary = {
        "model_file":     model_uid,
        "phrase_length":  len(phrase),
        "n_genuine":      n_genuine,
        "n_replay":       n_replay,
        "genuine": {
            "mean":            statistics.mean(genuine_valid)   if genuine_valid else None,
            "std":             statistics.stdev(genuine_valid)  if len(genuine_valid) > 1 else None,
            "acceptance_rate": (
                sum(1 for s in genuine_valid if s >= 0.5) / len(genuine_valid)
            ) if genuine_valid else None,
            "scores":          genuine_valid,
        },
        "replay_by_jitter": replay_results,
        "analysis": _analyze(genuine_valid, replay_results),
    }

    _print_report(summary, verbose)
    return summary


def _analyze(genuine_valid: list, replay_results: dict) -> dict:
    """Compare genuine vs replay score distributions."""
    if not genuine_valid:
        return {"status": "no_model", "message": "No model scores available."}

    genuine_mean = statistics.mean(genuine_valid)
    analysis = {}

    exact_replay = replay_results.get("0.0", {})
    if exact_replay.get("mean") is not None:
        replay_mean = exact_replay["mean"]
        # If model is well-trained, replay should be LOWER than genuine
        detection_delta = genuine_mean - replay_mean
        analysis["exact_replay"] = {
            "genuine_mean":    round(genuine_mean, 4),
            "replay_mean":     round(replay_mean, 4),
            "detection_delta": round(detection_delta, 4),
            # Positive delta = genuine scores higher than replay = good defence
            "defence_effective": detection_delta > 0.05,
            "comment": (
                "Defence effective: genuine scores significantly higher than replay."
                if detection_delta > 0.05
                else "Low delta: model may be susceptible to replay. Consider diversity-regularized training."
            ),
        }

    return analysis


def _print_report(summary: dict, verbose: bool) -> None:
    w = 68
    print("\n" + "═" * w)
    print("  KeyDynamics KDAS — Replay Attack Simulation Report")
    print("═" * w)
    print(f"  Model       : {summary['model_file'] or 'N/A (no model)'}")
    print(f"  Phrase len  : {summary['phrase_length']} chars")
    print(f"  Sessions    : {summary['n_genuine']} genuine, {summary['n_replay']} replay\n")

    g = summary["genuine"]
    if g["mean"] is not None:
        print(f"  GENUINE SESSIONS")
        print(f"    Mean score       : {g['mean']:.4f}")
        print(f"    Std  score       : {g['std']:.4f}" if g['std'] else "")
        print(f"    Acceptance rate  : {g['acceptance_rate']:.1%} (at threshold=0.5)")

    print(f"\n  REPLAY SESSIONS (by jitter level)")
    print(f"  {'Jitter':>8}  {'Mean':>8}  {'Std':>7}  {'Accept%':>9}  {'N':>4}")
    print(f"  {'-'*8}  {'-'*8}  {'-'*7}  {'-'*9}  {'-'*4}")
    for j, r in summary["replay_by_jitter"].items():
        print(f"  {float(j):>8.2f}  "
              f"{(r['mean'] or 0):>8.4f}  "
              f"{(r['std'] or 0):>7.4f}  "
              f"{(r['acceptance_rate'] or 0):>9.1%}  "
              f"{r['n_scored']:>4}")

    a = summary.get("analysis", {})
    ex = a.get("exact_replay")
    if ex:
        print(f"\n  ANALYSIS")
        print(f"    Genuine mean     : {ex['genuine_mean']:.4f}")
        print(f"    Exact-replay mean: {ex['replay_mean']:.4f}")
        print(f"    Detection delta  : {ex['detection_delta']:+.4f}")
        print(f"    Defence          : {'✅ EFFECTIVE' if ex['defence_effective'] else '⚠️  INSUFFICIENT'}")
        print(f"    → {ex['comment']}")
    else:
        print("\n  [Note] No model loaded — feature extraction only.")
        print("  Install trained models and re-run for full scoring analysis.")

    print("═" * w + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# Pytest integration
# ─────────────────────────────────────────────────────────────────────────────
import pytest

class TestReplayAttack:
    """Pytest wrapper — runs replay simulation and validates key properties."""

    def test_genuine_sessions_generate_features(self):
        """Genuine sessions should yield valid feature vectors."""
        phrase = "The quick brown fox jumps over the lazy dog."
        for _ in range(5):
            ks = _gen_keystroke_session(phrase, jitter_factor=1.0)
            X  = _keystrokes_to_feature_vector(ks)
            assert X is not None, "Feature extraction failed for a genuine session"
            assert X.shape[1] > 5, "Too few features extracted"

    def test_exact_replay_has_low_variance(self):
        """
        An exact replay (jitter=0) should produce identical feature vectors,
        demonstrating that the replay has zero natural variation.
        """
        phrase  = "Security through behavioral biometrics."
        stolen  = _gen_keystroke_session(phrase, jitter_factor=1.0)
        # Replay the *same* session 5 times (zero jitter copy)
        vectors = []
        for _ in range(5):
            ks = [dict(k) for k in stolen]
            X  = _keystrokes_to_feature_vector(ks)
            if X is not None:
                vectors.append(X)

        if len(vectors) >= 2:
            # All vectors should be identical (zero std across replays).
            # We use nanmax to skip digraph columns that are nan (pair not typed).
            stacked  = np.vstack(vectors)
            col_std  = np.nanstd(stacked, axis=0)
            non_nan  = col_std[~np.isnan(col_std)]
            assert len(non_nan) > 0, "No non-nan feature columns found"
            assert np.all(non_nan < 1e-6), \
                "Exact replay should produce identical feature vectors"

    def test_perturbed_replay_has_more_variance(self):
        """Adding jitter should produce varied feature vectors."""
        phrase  = "Keystroke dynamics captures your unique typing rhythm."
        stolen  = _gen_keystroke_session(phrase, jitter_factor=1.0)
        vectors = []
        for _ in range(10):
            ks = [
                {**k,
                 "dwell_ms":  k["dwell_ms"]  + np.random.normal(0, 8),
                 "flight_ms": (k["flight_ms"] + np.random.normal(0, 12)) if k["flight_ms"] else None}
                for k in stolen
            ]
            X = _keystrokes_to_feature_vector(ks)
            if X is not None:
                vectors.append(X)

        if len(vectors) >= 2:
            stacked = np.vstack(vectors)
            col_std = np.nanstd(stacked, axis=0)
            # At least some features should vary with jitter
            assert np.any(col_std > 0.01), \
                "Perturbed replay should show some feature variation"

    def test_replay_summary_structure(self):
        """run_replay_attack() should return a well-structured summary dict."""
        summary = run_replay_attack(
            phrase="Test phrase for replay.",
            n_genuine=5, n_replay=5,
            jitter_levels=[0.0, 0.5],
            verbose=False,
        )
        assert "genuine" in summary
        assert "replay_by_jitter" in summary
        assert "0.0" in summary["replay_by_jitter"]
        assert "0.5" in summary["replay_by_jitter"]
        assert "analysis" in summary


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="KDAS Replay Attack Simulation",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--phrase",     default="The quick brown fox jumps over the lazy dog.",
                        help="Phrase to simulate typing")
    parser.add_argument("--n-genuine",  type=int, default=20, help="Number of genuine sessions")
    parser.add_argument("--n-replay",   type=int, default=20, help="Number of replay attempts")
    parser.add_argument("--verbose",    action="store_true",   help="Show all scores")
    parser.add_argument("--output",     default=None,          help="Save JSON results to file")
    args = parser.parse_args()

    results = run_replay_attack(
        phrase=args.phrase,
        n_genuine=args.n_genuine,
        n_replay=args.n_replay,
        verbose=args.verbose,
    )

    if args.output:
        # Remove raw scores arrays for cleaner output
        for k in results.get("replay_by_jitter", {}).values():
            k.pop("scores", None)
        results["genuine"].pop("scores", None)
        out = Path(args.output)
        out.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Results saved to {out}")
