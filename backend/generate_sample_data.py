"""
generate_sample_data.py
=======================
KeyDynamics — Realistic Synthetic Keystroke Dataset Generator

Simulates multi-user typing sessions with three physiologically distinct
typist profiles. Output format exactly mirrors the browser export schema
so both real captured data and synthetic data flow into the same
feature extraction pipeline.

Typist profiles
---------------
  - fast_typist      : touch-typist, low dwell (60–90 ms), low flight (70–110 ms),
                       low variance, frequent key rollover (negative flight).
  - casual_typist    : moderate dwell (100–140 ms), moderate flight (150–220 ms).
  - hunt_and_peck    : high dwell (160–240 ms), high flight (250–400 ms), high variance.

Usage
-----
    python generate_sample_data.py
    python generate_sample_data.py --users 15 --sessions 25 --output ../data/raw/synthetic.json
"""

import argparse
import json
import math
import os
import random
import time
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Optional

import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# Benchmark phrase corpus
# ─────────────────────────────────────────────────────────────────────────────
BENCHMARK_PHRASES = [
    "The quick brown fox jumps over the lazy dog.",
    "Security through behavioral biometrics is the future.",
    "Keystroke dynamics captures your unique typing rhythm.",
    "Authentication beyond passwords is the next frontier.",
    "Every person types with a unique behavioral signature.",
    "MyP@ssw0rd!2025",
]

# Common English digraphs and their relative frequency weights
COMMON_DIGRAPHS = [
    ('t','h'), ('h','e'), ('i','n'), ('e','r'), ('a','n'),
    ('r','e'), ('o','n'), ('e','n'), ('a','t'), ('e','s'),
]

# Digraph-specific timing adjustment factors (relative to baseline flight)
DIGRAPH_TIMING_FACTORS = {
    ('t','h'): 0.85,  # 'th' is extremely common, typed faster
    ('h','e'): 0.88,
    ('i','n'): 0.92,
    ('e','r'): 0.90,
    ('a','n'): 0.93,
    ('r','e'): 0.91,
    ('o','n'): 0.94,
    ('e','n'): 0.93,
    ('a','t'): 0.89,
    ('e','s'): 0.87,
}


# ─────────────────────────────────────────────────────────────────────────────
# Typist profile dataclass
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class TypistProfile:
    name: str
    dwell_mean: float        # ms
    dwell_std: float         # ms
    flight_mean: float       # ms
    flight_std: float        # ms
    rollover_prob: float     # probability of negative flight (0–1)
    error_rate: float        # probability of pressing backspace per char
    jitter_scale: float      # multiplicative noise scale (0–1)
    wpm_range: tuple         # (min, max) approximate WPM

PROFILES = {
    "fast_typist": TypistProfile(
        name="fast_typist",
        dwell_mean=75.0,   dwell_std=10.0,
        flight_mean=90.0,  flight_std=15.0,
        rollover_prob=0.25,
        error_rate=0.02,
        jitter_scale=0.08,
        wpm_range=(75, 120),
    ),
    "casual_typist": TypistProfile(
        name="casual_typist",
        dwell_mean=120.0,  dwell_std=18.0,
        flight_mean=180.0, flight_std=30.0,
        rollover_prob=0.06,
        error_rate=0.04,
        jitter_scale=0.15,
        wpm_range=(40, 65),
    ),
    "hunt_and_peck": TypistProfile(
        name="hunt_and_peck",
        dwell_mean=200.0,  dwell_std=40.0,
        flight_mean=320.0, flight_std=80.0,
        rollover_prob=0.01,
        error_rate=0.07,
        jitter_scale=0.30,
        wpm_range=(15, 35),
    ),
}


# ─────────────────────────────────────────────────────────────────────────────
# Session simulator
# ─────────────────────────────────────────────────────────────────────────────
class SessionSimulator:
    """
    Generates a single keystroke session for a user with a given typist profile,
    adding per-user trait offsets so each user has a consistent (but noisy)
    individual typing style.
    """

    DWELL_MIN = 10.0
    DWELL_MAX = 2000.0

    def __init__(self, profile: TypistProfile, user_seed: int):
        self.profile = profile
        self.rng = np.random.default_rng(user_seed)
        # Permanent per-user offsets — introduce individual variation within profile
        self.user_dwell_offset  = self.rng.normal(0, profile.dwell_std * 0.3)
        self.user_flight_offset = self.rng.normal(0, profile.flight_std * 0.3)

    def sample_dwell(self, key: Optional[str] = None) -> float:
        """Sample dwell time with clipping."""
        base = self.profile.dwell_mean + self.user_dwell_offset
        d = self.rng.normal(base, self.profile.dwell_std)
        d = max(self.DWELL_MIN, min(self.DWELL_MAX, d))
        return round(float(d), 2)

    def sample_flight(self, prev_key: Optional[str] = None,
                      curr_key: Optional[str] = None) -> float:
        """
        Sample flight time. Applies digraph-specific timing factor if the
        (prev_key, curr_key) pair is a known common digraph. Allows negative
        values if rollover occurs.
        """
        base   = self.profile.flight_mean + self.user_flight_offset
        factor = 1.0
        if prev_key and curr_key:
            factor = DIGRAPH_TIMING_FACTORS.get((prev_key, curr_key), 1.0)

        f = self.rng.normal(base * factor, self.profile.flight_std)
        # Simulate key rollover: flip sign with rollover_prob
        if self.rng.random() < self.profile.rollover_prob:
            f = -abs(f) * self.rng.uniform(0.1, 0.4)
        return round(float(f), 2)

    def simulate_session(self, user_id: str, phrase: str,
                         session_idx: int, start_epoch_ms: float) -> dict:
        """
        Simulate typing a full phrase and return a session dict matching the
        browser export schema.
        """
        keystrokes = []
        ts = 0.0  # relative ms from session start
        prev_key: Optional[str] = None
        prev_keyup_ts: Optional[float] = None
        idx = 0

        for char in phrase:
            # Determine key code (simplified ASCII-based)
            key_code = ord(char)
            key_name = char
            key_label = char

            # Dwell
            dwell = self.sample_dwell(char)

            # Flight (from previous keyup to this keydown)
            if prev_keyup_ts is not None:
                flight = self.sample_flight(prev_key, char)
                keydown_ts = prev_keyup_ts + flight
            else:
                flight     = None
                keydown_ts = ts

            keyup_ts = keydown_ts + dwell

            # Validate dwell
            if dwell < self.DWELL_MIN or dwell > self.DWELL_MAX:
                prev_keyup_ts = keyup_ts
                ts            = keyup_ts
                continue

            keystrokes.append({
                "index":      idx,
                "key_code":   key_code,
                "key_label":  key_label,
                "key_name":   key_name,
                "keydown_ts": round(keydown_ts, 2),
                "keyup_ts":   round(keyup_ts, 2),
                "dwell_ms":   round(dwell, 2),
                "flight_ms":  round(flight, 2) if flight is not None else None,
            })
            idx += 1

            # Simulate backspace error
            if self.rng.random() < self.profile.error_rate:
                bs_dwell    = self.sample_dwell()
                bs_flight   = self.sample_flight()
                bs_keydown  = keyup_ts + bs_flight
                bs_keyup    = bs_keydown + bs_dwell
                keystrokes.append({
                    "index":      idx,
                    "key_code":   8,
                    "key_label":  "Backspace",
                    "key_name":   "Backspace",
                    "keydown_ts": round(bs_keydown, 2),
                    "keyup_ts":   round(bs_keyup, 2),
                    "dwell_ms":   round(bs_dwell, 2),
                    "flight_ms":  round(bs_flight, 2),
                })
                idx       += 1
                keyup_ts   = bs_keyup

            prev_key      = char
            prev_keyup_ts = keyup_ts
            ts            = keyup_ts

        # Compute stats
        dwells  = [k["dwell_ms"]  for k in keystrokes if k["dwell_ms"]  is not None]
        flights = [k["flight_ms"] for k in keystrokes if k["flight_ms"] is not None]
        errors  = sum(1 for k in keystrokes if k["key_name"] == "Backspace")
        total   = len(keystrokes)
        dur_min = (ts / 1000) / 60 if ts > 0 else 0.01
        chars   = sum(1 for k in keystrokes if len(k["key_name"]) == 1)

        stats = {
            "keystroke_count": total,
            "avg_dwell_ms":    round(float(np.mean(dwells)), 2)  if dwells  else 0,
            "std_dwell_ms":    round(float(np.std(dwells)),  2)  if dwells  else 0,
            "avg_flight_ms":   round(float(np.mean(flights)),2)  if flights else 0,
            "std_flight_ms":   round(float(np.std(flights)), 2)  if flights else 0,
            "wpm":             round((chars / 5) / dur_min)       if dur_min  else 0,
            "error_rate_pct":  round((errors / total) * 100, 2)  if total   else 0,
        }

        end_epoch_ms = start_epoch_ms + ts

        return {
            "id":         f"{user_id}_{session_idx}",
            "user_id":    user_id,
            "mode":       "fixed",
            "phrase":     phrase,
            "start_time": int(start_epoch_ms),
            "end_time":   int(end_epoch_ms),
            "keystrokes": keystrokes,
            "stats":      stats,
            "metadata":   {
                "synthetic": True,
                "profile":   self.profile.name,
            },
        }


# ─────────────────────────────────────────────────────────────────────────────
# Dataset generator
# ─────────────────────────────────────────────────────────────────────────────
def generate_dataset(
    n_users_per_profile: int = 5,
    n_sessions_per_user: int = 20,
    output_path: str = "../data/raw/synthetic.json",
    seed: int = 42,
) -> list[dict]:
    """
    Generate a full multi-user synthetic dataset and write it to disk.

    Parameters
    ----------
    n_users_per_profile : int
        Number of synthetic users to generate for each typist profile.
    n_sessions_per_user : int
        Number of sessions per user (each with a different benchmark phrase).
    output_path : str
        Where to write the JSON output.
    seed : int
        Global random seed for reproducibility.

    Returns
    -------
    list[dict]
        Flat list of all generated sessions.
    """
    rng_global = random.Random(seed)
    all_sessions: list[dict] = []

    total_users = n_users_per_profile * len(PROFILES)
    print(f"[KDAS] Generating dataset: {total_users} users × {n_sessions_per_user} sessions = "
          f"{total_users * n_sessions_per_user} total sessions\n")

    for profile_name, profile in PROFILES.items():
        for u in range(n_users_per_profile):
            user_id   = f"{profile_name[:4]}_user{u+1:02d}"
            user_seed = seed + hash(user_id) & 0xFFFF
            sim       = SessionSimulator(profile, user_seed)

            print(f"  Simulating {user_id} ({profile_name}) ... ", end="", flush=True)

            start_epoch = time.time() * 1000 - (n_sessions_per_user * 120_000)

            for s in range(n_sessions_per_user):
                phrase       = BENCHMARK_PHRASES[s % len(BENCHMARK_PHRASES)]
                session      = sim.simulate_session(user_id, phrase, s + 1, start_epoch)
                all_sessions.append(session)
                start_epoch += rng_global.uniform(60_000, 180_000)

            print(f"[OK] ({n_sessions_per_user} sessions)")

    # Write output
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "kdas_version": "1.0",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "generator":    "generate_sample_data.py",
        "profiles":     list(PROFILES.keys()),
        "total_users":  total_users,
        "sessions":     all_sessions,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    size_kb = output_path.stat().st_size / 1024
    print(f"\n[KDAS] Dataset written -> {output_path}  ({len(all_sessions)} sessions, {size_kb:.1f} KB)")
    return all_sessions


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────────────────────────────────────
def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="KeyDynamics — Synthetic Keystroke Dataset Generator",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--users",    type=int, default=5,
                   help="Users per typist profile (fast/casual/hunt-peck).")
    p.add_argument("--sessions", type=int, default=20,
                   help="Sessions per user.")
    p.add_argument("--output",   type=str,
                   default=str(Path(__file__).parent.parent / "data" / "raw" / "synthetic.json"),
                   help="Output JSON path.")
    p.add_argument("--seed",     type=int, default=42,
                   help="Global random seed.")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    generate_dataset(
        n_users_per_profile=args.users,
        n_sessions_per_user=args.sessions,
        output_path=args.output,
        seed=args.seed,
    )
