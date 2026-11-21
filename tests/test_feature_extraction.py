"""
tests/test_feature_extraction.py
=================================
KeyDynamics KDAS — Unit tests for feature_extraction.py

Tests cover:
  - IQR outlier filter (edge cases)
  - extract_session_features: normal session, short session, all-negative flights
  - Digraph latency extraction (correct pair matching)
  - run_pipeline: CSV output, label map, column order
  - Privacy: raw text is never present in feature output
"""

import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pytest

# Resolve import path
sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))
from feature_extraction import (
    DIGRAPH_COLS,
    TOP_DIGRAPHS,
    extract_session_features,
    iqr_filter,
    run_pipeline,
)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def make_keystroke(
    key_name: str,
    keydown_ts: float,
    dwell_ms: float = 80.0,
    flight_ms: Optional[float] = None,
) -> dict:
    """Build a minimal keystroke dict matching the browser export schema."""
    return {
        "key_name":   key_name,
        "dwell_ms":   dwell_ms,
        "flight_ms":  flight_ms,
        "keydown_ts": keydown_ts,
        "keyup_ts":   keydown_ts + dwell_ms,
    }


def make_session(user_id: str = "test_user", keystrokes: Optional[list] = None) -> dict:
    """Build a minimal session dict."""
    ks = keystrokes or []
    ts_list = [k["keydown_ts"] for k in ks if k.get("keydown_ts") is not None]
    return {
        "id":         f"sess_{user_id}",
        "user_id":    user_id,
        "keystrokes": ks,
        "start_time": min(ts_list) if ts_list else 0,
        "end_time":   max(ts_list) if ts_list else 1000,
    }


def make_typing_session(phrase: str, user_id: str = "test_user") -> dict:
    """Simulate typing a phrase with realistic timing."""
    keystrokes = []
    ts = 1000.0
    prev_keyup = None
    for ch in phrase:
        dwell  = 75 + np.random.uniform(-20, 20)
        flight = (ts - prev_keyup) if prev_keyup is not None else None
        ks = make_keystroke(ch, ts, dwell, flight)
        keystrokes.append(ks)
        prev_keyup = ts + dwell
        ts += dwell + abs(np.random.uniform(80, 200))
    return make_session(user_id, keystrokes)


# ─────────────────────────────────────────────────────────────────────────────
# IQR filter tests
# ─────────────────────────────────────────────────────────────────────────────
class TestIqrFilter:
    def test_empty_list(self):
        assert iqr_filter([]) == []

    def test_short_list_returned_unchanged(self):
        values = [10, 20, 30]
        assert iqr_filter(values) == values

    def test_removes_extreme_outliers(self):
        # 999 is a gross outlier; should be removed
        values = [80, 85, 90, 75, 82, 88, 999]
        filtered = iqr_filter(values)
        assert 999 not in filtered
        assert len(filtered) == 6

    def test_keeps_all_in_tight_cluster(self):
        values = [100, 101, 99, 100, 102]
        filtered = iqr_filter(values)
        assert len(filtered) == 5

    def test_returns_list(self):
        assert isinstance(iqr_filter([10, 20, 30, 40]), list)

    def test_all_same_value(self):
        # IQR = 0 → nothing is outside bounds
        values = [50.0] * 10
        filtered = iqr_filter(values)
        assert len(filtered) == 10


# ─────────────────────────────────────────────────────────────────────────────
# extract_session_features tests
# ─────────────────────────────────────────────────────────────────────────────
class TestExtractSessionFeatures:
    def test_returns_none_for_too_short_session(self):
        session = make_session("user1", [make_keystroke("a", 0, 80)])
        assert extract_session_features(session) is None

    def test_returns_none_for_empty_keystrokes(self):
        session = make_session("user1", [])
        assert extract_session_features(session) is None

    def test_normal_session_returns_dict(self):
        session = make_typing_session("Hello world test phrase one.")
        result = extract_session_features(session)
        assert result is not None
        assert isinstance(result, dict)

    def test_all_required_keys_present(self):
        session = make_typing_session("The quick brown fox")
        feat = extract_session_features(session)
        required = [
            "session_id", "user_id", "avg_dwell_ms", "std_dwell_ms",
            "avg_flight_ms", "std_flight_ms", "wpm", "error_rate_pct",
            "keystroke_count", "speed_consistency", "rollover_rate",
            "dwell_flight_ratio",
        ]
        for key in required:
            assert key in feat, f"Missing key: {key}"

    def test_user_id_preserved(self):
        session = make_typing_session("test phrase", "alice")
        feat = extract_session_features(session)
        assert feat["user_id"] == "alice"

    def test_raw_text_never_in_features(self):
        """Privacy: the actual typed text must NOT appear in feature output."""
        secret = "my_secret_password_XYZ"
        session = make_typing_session(secret, "user1")
        feat = extract_session_features(session)
        feat_json = json.dumps(feat)
        assert secret not in feat_json, "Raw text found in features — privacy violation!"

    def test_avg_dwell_is_positive(self):
        session = make_typing_session("The quick brown fox", "u1")
        feat = extract_session_features(session)
        assert feat["avg_dwell_ms"] > 0

    def test_wpm_is_non_negative(self):
        session = make_typing_session("Hello world", "u1")
        feat = extract_session_features(session)
        assert feat["wpm"] >= 0

    def test_error_rate_with_backspace(self):
        ks = [make_keystroke("a", 100 + i * 200, 80) for i in range(5)]
        ks.append(make_keystroke("Backspace", 100 + 5 * 200, 80))
        session = make_session("u1", ks)
        feat = extract_session_features(session)
        assert feat is not None
        assert feat["error_rate_pct"] > 0

    def test_rollover_rate_with_negative_flights(self):
        """Negative flight times (rollover) should be counted in rollover_rate."""
        ts = 1000.0
        ks = []
        prev_keyup = None
        for i, ch in enumerate("abcdefgh"):
            dwell  = 80.0
            # Alternate positive/negative flights
            flight = -15.0 if (i % 2 == 1 and prev_keyup is not None) else (
                (ts - prev_keyup) if prev_keyup else None
            )
            k = make_keystroke(ch, ts, dwell, flight)
            ks.append(k)
            prev_keyup = ts + dwell
            ts += dwell + 50
        session = make_session("u1", ks)
        feat = extract_session_features(session)
        assert feat is not None
        assert feat["rollover_rate"] > 0

    def test_digraph_columns_present(self):
        """All digraph columns must be present (may be None if pair not typed)."""
        session = make_typing_session("the quick brown fox over", "u1")
        feat = extract_session_features(session)
        for col in DIGRAPH_COLS:
            assert col in feat, f"Digraph column missing: {col}"

    def test_th_digraph_extracted_from_the(self):
        """'th' and 'he' digraphs should be extracted when the phrase contains them.
        Note: extract_session_features requires >= 5 keystrokes — use a longer phrase.
        """
        # "the three" → 9 chars, contains both 'th' (pos 0→1) and 'he' (pos 1→2, 6→7)
        phrase = "the three"
        ks = []
        ts = 0.0
        for ch in phrase:
            dwell  = 80.0
            flight = 50.0
            ks.append(make_keystroke(ch, ts, dwell, flight))
            ts += 200
        session = make_session("u1", ks)
        feat = extract_session_features(session)
        assert feat is not None, (
            "extract_session_features returned None — session too short or all dwells filtered"
        )
        # 'the three' contains digraph 'th' and 'he'
        assert feat.get("digraph_th") is not None, "digraph_th should be extracted from 'the three'"
        assert feat.get("digraph_he") is not None, "digraph_he should be extracted from 'the three'"

    def test_keystroke_count_matches(self):
        phrase = "abcde"
        ks = [make_keystroke(ch, 100 + i * 200, 80) for i, ch in enumerate(phrase)]
        session = make_session("u1", ks)
        feat = extract_session_features(session)
        assert feat["keystroke_count"] == len(phrase)


# ─────────────────────────────────────────────────────────────────────────────
# run_pipeline tests (integration, file-based)
# ─────────────────────────────────────────────────────────────────────────────
class TestRunPipeline:
    @pytest.fixture
    def tmp_input(self, tmp_path):
        """Write a small synthetic dataset to a temp JSON file."""
        sessions = []
        for uid in ("userA", "userB"):
            for _ in range(8):
                s = make_typing_session("The quick brown fox jumps over.", uid)
                sessions.append(s)
        data = {"sessions": sessions}
        p = tmp_path / "raw.json"
        p.write_text(json.dumps(data), encoding="utf-8")
        return str(p)

    def test_pipeline_produces_csv(self, tmp_input, tmp_path):
        out_csv = str(tmp_path / "features.csv")
        lm_path = str(tmp_path / "label_map.json")
        df = run_pipeline(tmp_input, out_csv, lm_path)
        assert Path(out_csv).exists()
        assert isinstance(df, pd.DataFrame)
        assert len(df) > 0

    def test_pipeline_label_map_created(self, tmp_input, tmp_path):
        out_csv = str(tmp_path / "features.csv")
        lm_path = str(tmp_path / "label_map.json")
        run_pipeline(tmp_input, out_csv, lm_path)
        assert Path(lm_path).exists()
        lm = json.loads(Path(lm_path).read_text())
        assert "userA" in lm
        assert "userB" in lm

    def test_pipeline_both_users_present(self, tmp_input, tmp_path):
        out_csv = str(tmp_path / "features.csv")
        lm_path = str(tmp_path / "label_map.json")
        df = run_pipeline(tmp_input, out_csv, lm_path)
        users = set(df["user_id"].unique())
        assert "userA" in users
        assert "userB" in users

    def test_pipeline_no_raw_text_in_csv(self, tmp_input, tmp_path):
        """Verify the CSV contains no raw text strings from the typing sessions."""
        out_csv = str(tmp_path / "features.csv")
        lm_path = str(tmp_path / "label_map.json")
        run_pipeline(tmp_input, out_csv, lm_path)
        csv_text = Path(out_csv).read_text()
        assert "quick" not in csv_text, "Typed text leaked into CSV output!"
        assert "jumps" not in csv_text, "Typed text leaked into CSV output!"
