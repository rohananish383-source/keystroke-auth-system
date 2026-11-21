"""
feature_extraction.py
=====================
KeyDynamics — Signal Preprocessing & Feature Extraction Pipeline

Ingests raw keystroke JSON (either browser-exported or synthetic) and
produces a clean feature matrix ready for model training.

Feature vector per session (13+ features)
------------------------------------------
  1.  avg_dwell_ms         — Mean key dwell time
  2.  std_dwell_ms         — Standard deviation of dwell (rhythm stability)
  3.  avg_flight_ms        — Mean flight time (including rollover / negative)
  4.  std_flight_ms        — Standard deviation of flight time
  5.  wpm                  — Net typing speed (chars/5/minutes)
  6.  error_rate_pct       — % of keystrokes that are backspace/delete
  7.  keystroke_count      — Total valid keystrokes
  8.  speed_consistency    — Std dev of inter-keystroke intervals (IKI)
  9.  rollover_rate        — Fraction of negative flight times (key rollover)
  10. dwell_flight_ratio   — avg_dwell / avg_flight (typing pattern shape)
  + digraph_XX             — Mean flight time for top-10 common digraphs

IQR outlier removal is applied per-feature (1.5 × IQR) before
computing digraph aggregates and summary stats.

Usage
-----
    python feature_extraction.py
    python feature_extraction.py \\
        --input  ../data/raw/synthetic.json \\
        --output ../data/processed/features.csv \\
        --label-map ../data/processed/label_map.json

The script also accepts a directory of JSON files (--input ../data/raw/).
"""

import argparse
import json
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────
DWELL_MIN_MS  =  10.0
DWELL_MAX_MS  = 2000.0
IQR_FACTOR    = 1.5

# Top-10 common English digraphs (letter pairs)
TOP_DIGRAPHS = [
    ('t','h'), ('h','e'), ('i','n'), ('e','r'), ('a','n'),
    ('r','e'), ('o','n'), ('e','n'), ('a','t'), ('e','s'),
]
DIGRAPH_COLS = [f"digraph_{''.join(d)}" for d in TOP_DIGRAPHS]


# ─────────────────────────────────────────────────────────────────────────────
# IQR-based outlier filter
# ─────────────────────────────────────────────────────────────────────────────
def iqr_filter(values: list[float], factor: float = IQR_FACTOR) -> list[float]:
    """
    Remove values outside [Q1 - factor*IQR, Q3 + factor*IQR].
    Returns the filtered list (may be empty).
    """
    if len(values) < 4:
        return values
    arr = np.array(values, dtype=float)
    q1, q3 = np.percentile(arr, [25, 75])
    iqr    = q3 - q1
    lo, hi = q1 - factor * iqr, q3 + factor * iqr
    filtered = arr[(arr >= lo) & (arr <= hi)]
    return filtered.tolist()


# ─────────────────────────────────────────────────────────────────────────────
# Per-session feature extraction
# ─────────────────────────────────────────────────────────────────────────────
def extract_session_features(session: dict) -> Optional[dict]:
    """
    Extract the full feature vector for a single session dict.

    Parameters
    ----------
    session : dict
        Raw session dict matching the KDAS browser export schema.

    Returns
    -------
    dict | None
        Feature dict, or None if the session is too short to be useful.
    """
    keystrokes = session.get("keystrokes", [])
    if len(keystrokes) < 5:
        return None

    user_id    = session.get("user_id", "unknown")
    session_id = session.get("id", "")

    # ── Extract raw timing arrays ────────────────────────────────────────────
    dwells  = []
    flights = []
    ikis    = []  # inter-keystroke intervals (time between consecutive keydowns)
    error_count = 0

    # For digraph extraction: keep (prev_char, curr_char, flight_ms) triples
    digraph_pairs: list[tuple[str, str, float]] = []

    prev_keydown_ts: Optional[float] = None
    prev_char: Optional[str]         = None

    for ks in keystrokes:
        key_name  = ks.get("key_name", "")
        dwell_ms  = ks.get("dwell_ms")
        flight_ms = ks.get("flight_ms")
        kd_ts     = ks.get("keydown_ts")

        # Error key tracking
        if key_name in ("Backspace", "Delete"):
            error_count += 1

        # Dwell outlier check (hard limits)
        if dwell_ms is not None:
            if DWELL_MIN_MS <= dwell_ms <= DWELL_MAX_MS:
                dwells.append(float(dwell_ms))

        # Flight (allow negative for rollover)
        if flight_ms is not None:
            flights.append(float(flight_ms))

            # Digraph latency: only for single printable characters
            if (prev_char and len(prev_char) == 1 and
                    len(key_name) == 1 and key_name not in ("\n", "\t")):
                digraph_pairs.append((prev_char.lower(), key_name.lower(), float(flight_ms)))

        # IKI: time between consecutive keydowns
        if prev_keydown_ts is not None and kd_ts is not None:
            iki = float(kd_ts) - prev_keydown_ts
            if 0 < iki < 3000:  # plausible range
                ikis.append(iki)

        if kd_ts is not None:
            prev_keydown_ts = float(kd_ts)
        prev_char = key_name

    # ── IQR filtering ────────────────────────────────────────────────────────
    dwells_f  = iqr_filter(dwells)
    flights_f = iqr_filter([f for f in flights if f >= 0])  # filter outliers on non-negative only
    ikis_f    = iqr_filter(ikis)

    if not dwells_f:
        return None

    total_ks  = len(keystrokes)
    char_ks   = sum(1 for k in keystrokes
                    if len(k.get("key_name","")) == 1 and k["key_name"] not in ("\n","\t"))

    # WPM
    start_ms = session.get("start_time", 0)
    end_ms   = session.get("end_time",   0)
    dur_min  = max((end_ms - start_ms) / 60_000, 0.01) if end_ms > start_ms else None
    if dur_min is None:
        # Estimate from keystroke timestamps
        all_ts = [k.get("keydown_ts") for k in keystrokes if k.get("keydown_ts") is not None]
        if len(all_ts) >= 2:
            dur_min = max((max(all_ts) - min(all_ts)) / 60_000, 0.01)
        else:
            dur_min = 0.5

    wpm = round((char_ks / 5) / dur_min) if char_ks > 0 else 0

    # Rollover rate
    neg_flights   = [f for f in flights if f < 0]
    rollover_rate = len(neg_flights) / max(len(flights), 1)

    # Dwell/flight ratio
    avg_dwell_f  = float(np.mean(dwells_f))
    avg_flight_f = float(np.mean(flights_f)) if flights_f else 0.0
    dwell_flight_ratio = avg_dwell_f / max(abs(avg_flight_f), 1.0)

    # ── Digraph latencies ────────────────────────────────────────────────────
    digraph_features: dict[str, Optional[float]] = {}
    for dg in TOP_DIGRAPHS:
        col    = f"digraph_{''.join(dg)}"
        values = [v for (a, b, v) in digraph_pairs if (a, b) == dg]
        if values:
            filtered = iqr_filter(values)
            digraph_features[col] = round(float(np.mean(filtered)), 2) if filtered else None
        else:
            digraph_features[col] = None

    # ── Assemble feature dict ────────────────────────────────────────────────
    features = {
        "session_id":       session_id,
        "user_id":          user_id,
        # Core timing features
        "avg_dwell_ms":     round(avg_dwell_f, 2),
        "std_dwell_ms":     round(float(np.std(dwells_f)),       2) if len(dwells_f)  > 1 else 0.0,
        "avg_flight_ms":    round(float(np.mean(flights)),       2) if flights         else 0.0,
        "std_flight_ms":    round(float(np.std(flights_f)),      2) if len(flights_f) > 1 else 0.0,
        "wpm":              wpm,
        "error_rate_pct":   round((error_count / total_ks) * 100, 2) if total_ks > 0 else 0.0,
        "keystroke_count":  total_ks,
        "speed_consistency":round(float(np.std(ikis_f)), 2) if len(ikis_f) > 1 else 0.0,
        "rollover_rate":    round(rollover_rate, 4),
        "dwell_flight_ratio": round(dwell_flight_ratio, 4),
    }
    features.update(digraph_features)
    return features


# ─────────────────────────────────────────────────────────────────────────────
# Load JSON input(s)
# ─────────────────────────────────────────────────────────────────────────────
def load_sessions(input_path: str) -> list[dict]:
    """
    Load sessions from a JSON file or all JSON files in a directory.
    Handles both the browser export format and the synthetic generator format.
    """
    p = Path(input_path)
    json_files = list(p.glob("*.json")) if p.is_dir() else [p]

    if not json_files:
        raise FileNotFoundError(f"No JSON files found at: {input_path}")

    all_sessions = []
    for f in json_files:
        with open(f, encoding="utf-8") as fh:
            data = json.load(fh)

        # Handle both formats:
        #   { "sessions": [...] }  ← synthetic generator / full export
        #   [ {...}, {...} ]       ← legacy flat array
        if isinstance(data, list):
            all_sessions.extend(data)
        elif isinstance(data, dict) and "sessions" in data:
            all_sessions.extend(data["sessions"])
        else:
            # Treat as a single session
            all_sessions.append(data)

    print(f"[KDAS] Loaded {len(all_sessions)} sessions from {len(json_files)} file(s).")
    return all_sessions


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline runner
# ─────────────────────────────────────────────────────────────────────────────
def run_pipeline(
    input_path:  str = "../data/raw",
    output_path: str = "../data/processed/features.csv",
    label_map_path: str = "../data/processed/label_map.json",
) -> pd.DataFrame:
    """
    Full extraction pipeline:
      1. Load sessions from disk
      2. Extract feature vector per session (with IQR outlier removal)
      3. Build integer label map (user_id → integer)
      4. Write features.csv and label_map.json

    Returns
    -------
    pd.DataFrame
        Feature matrix with user_id column preserved.
    """
    sessions = load_sessions(input_path)

    records: list[dict] = []
    skipped = 0
    for s in sessions:
        feat = extract_session_features(s)
        if feat is None:
            skipped += 1
        else:
            records.append(feat)

    if not records:
        raise RuntimeError("No valid features could be extracted. Check your input data.")

    df = pd.DataFrame(records)

    # Column ordering — fixed cols first, then digraph cols
    fixed_cols  = [
        "session_id", "user_id",
        "avg_dwell_ms", "std_dwell_ms", "avg_flight_ms", "std_flight_ms",
        "wpm", "error_rate_pct", "keystroke_count", "speed_consistency",
        "rollover_rate", "dwell_flight_ratio",
    ]
    col_order = fixed_cols + [c for c in DIGRAPH_COLS if c in df.columns]
    df = df[[c for c in col_order if c in df.columns]]

    # ── Build user label map ──────────────────────────────────────────────────
    users      = sorted(df["user_id"].unique())
    label_map  = {uid: i for i, uid in enumerate(users)}
    df["label"] = df["user_id"].map(label_map)

    # ── Write outputs ─────────────────────────────────────────────────────────
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_p, index=False)

    lm_p = Path(label_map_path)
    lm_p.parent.mkdir(parents=True, exist_ok=True)
    with open(lm_p, "w", encoding="utf-8") as f:
        json.dump(label_map, f, indent=2)

    # ── Summary ───────────────────────────────────────────────────────────────
    n_users  = df["user_id"].nunique()
    n_feats  = df.shape[1] - 3  # exclude session_id, user_id, label
    miss_pct = df.isnull().mean().mean() * 100

    print(f"\n[KDAS] Feature extraction complete")
    print(f"       Sessions extracted : {len(records)}")
    print(f"       Sessions skipped   : {skipped}")
    print(f"       Unique users       : {n_users}")
    print(f"       Feature columns    : {n_feats}")
    print(f"       Missing rate       : {miss_pct:.1f}%")
    print(f"       Output CSV         : {out_p}")
    print(f"       Label map          : {lm_p}\n")

    # Per-user session counts
    print("[KDAS] Sessions per user:")
    for uid, cnt in df["user_id"].value_counts().items():
        print(f"       {uid:<30} {cnt:>4} sessions")

    return df


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
def _parse_args() -> argparse.Namespace:
    base = Path(__file__).parent.parent
    p = argparse.ArgumentParser(
        description="KeyDynamics — Feature Extraction Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--input",     default=str(base / "data" / "raw"),
                   help="Path to raw JSON file or directory of JSON files.")
    p.add_argument("--output",    default=str(base / "data" / "processed" / "features.csv"),
                   help="Output path for extracted feature CSV.")
    p.add_argument("--label-map", default=str(base / "data" / "processed" / "label_map.json"),
                   help="Output path for user→integer label map JSON.")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_pipeline(
        input_path    = args.input,
        output_path   = args.output,
        label_map_path= args.label_map,
    )
