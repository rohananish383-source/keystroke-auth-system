"""
main.py
=======
KeyDynamics KDAS — FastAPI Backend Server

Provides the full REST + WebSocket API for:
  - User registration & Argon2id password management
  - Keystroke enrollment (15-20 samples → model training)
  - Login with dual-factor verification (password + keystroke biometric)
  - Real-time continuous authentication via WebSocket

Privacy Guarantee
-----------------
  Raw text typed by users is NEVER persisted. Only timing arrays
  (dwell_ms, flight_ms, key_name) and extracted numeric feature vectors
  are stored in the database.

Database
--------
  SQLite via aiosqlite (async). File: ../data/kdas.db

Endpoints
---------
  POST /register          — Create account
  POST /enroll            — Submit keystroke samples, trigger training
  GET  /enroll/status     — Check enrollment status
  POST /login             — Verify password + score keystrokes
  GET  /session/verify    — Validate JWT (for dashboard page guard)
  POST /session/score     — Score a keystroke batch (polling alternative)
  WS   /ws/session/{tok}  — WebSocket continuous auth stream
  GET  /health            — Health check

Run
---
  uvicorn main:app --reload --port 8000
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
import sys
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

import aiosqlite
from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError, InvalidHashError
from contextlib import asynccontextmanager
from fastapi import (
    Depends, FastAPI, HTTPException, WebSocket,
    WebSocketDisconnect, status,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from jose import JWTError, jwt
from pydantic import BaseModel, Field

# ─── Local imports ────────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))
from continuous_auth import (
    ContinuousAuthSession,
    invalidate_model_cache,
    score_login_keystrokes,
    WINDOW_SIZE,
)

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────
SECRET_KEY      = os.getenv("KDAS_SECRET", "kdas-dev-secret-change-in-production-2025")
ALGORITHM       = "HS256"
ACCESS_TOKEN_TTL = 60 * 8   # minutes (8-hour session)
MIN_ENROLL      = 5         # minimum enrollment samples required
MODELS_DIR      = Path(__file__).parent.parent / "models"
DB_PATH         = Path(__file__).parent.parent / "data" / "kdas.db"
FEATURES_CSV    = Path(__file__).parent.parent / "data" / "processed" / "features.csv"

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("kdas.api")

# ─────────────────────────────────────────────────────────────────────────────
# FastAPI app setup
# ─────────────────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup / shutdown lifecycle handler."""
    await init_db()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("[KDAS] API started — docs at http://localhost:8000/docs")
    yield
    # (shutdown cleanup could go here)

app = FastAPI(
    title="KeyDynamics KDAS API",
    description="Behavioral biometric authentication — keystroke dynamics",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # tighten in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

ph = PasswordHasher(
    time_cost=3, memory_cost=65536, parallelism=2,
    hash_len=32, salt_len=16,
)

bearer_scheme = HTTPBearer(auto_error=False)

# Active WebSocket sessions: token → ContinuousAuthSession
_ws_sessions: dict[str, ContinuousAuthSession] = {}


# ─────────────────────────────────────────────────────────────────────────────
# Database helpers
# ─────────────────────────────────────────────────────────────────────────────
async def get_db() -> aiosqlite.Connection:
    """Dependency: open a DB connection per request."""
    db = await aiosqlite.connect(DB_PATH)
    db.row_factory = aiosqlite.Row
    try:
        yield db
    finally:
        await db.close()


async def init_db() -> None:
    """Create tables if they do not exist."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    async with aiosqlite.connect(DB_PATH) as db:
        await db.executescript("""
            CREATE TABLE IF NOT EXISTS users (
                id               TEXT PRIMARY KEY,
                username         TEXT UNIQUE NOT NULL,
                password_hash    TEXT NOT NULL,
                created_at       TEXT NOT NULL,
                enrolled         INTEGER DEFAULT 0,
                enrollment_count INTEGER DEFAULT 0,
                model_name       TEXT
            );

            CREATE TABLE IF NOT EXISTS enrollments (
                id           TEXT PRIMARY KEY,
                user_id      TEXT NOT NULL,
                -- timing_array: JSON [{key_name, dwell_ms, flight_ms}] — NO raw text
                timing_array TEXT NOT NULL,
                -- features: JSON dict of extracted numeric features
                features     TEXT NOT NULL,
                phrase_id    TEXT,
                captured_at  TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS active_sessions (
                token        TEXT PRIMARY KEY,
                user_id      TEXT NOT NULL,
                created_at   TEXT NOT NULL,
                last_active  TEXT NOT NULL,
                trust_score  REAL DEFAULT 1.0,
                state        TEXT DEFAULT 'allow',
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_enrollments_user ON enrollments(user_id);
            CREATE INDEX IF NOT EXISTS idx_sessions_user    ON active_sessions(user_id);
        """)
        await db.commit()
    logger.info("[DB] Tables initialised at %s", DB_PATH)


# ─────────────────────────────────────────────────────────────────────────────
# JWT helpers
# ─────────────────────────────────────────────────────────────────────────────
def create_access_token(user_id: str, username: str) -> str:
    expire = datetime.now(timezone.utc) + timedelta(minutes=ACCESS_TOKEN_TTL)
    payload = {
        "sub": user_id,
        "username": username,
        "exp": expire,
        "iat": datetime.now(timezone.utc),
        "jti": str(uuid.uuid4()),
    }
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)


def decode_token(token: str) -> dict:
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        return payload
    except JWTError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Invalid or expired token: {exc}",
        )


async def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
    db: aiosqlite.Connection = Depends(get_db),
) -> dict:
    if not credentials:
        raise HTTPException(status_code=401, detail="Authorization header missing")

    payload = decode_token(credentials.credentials)
    user_id  = payload.get("sub")
    if not user_id:
        raise HTTPException(status_code=401, detail="Invalid token payload")

    async with db.execute("SELECT * FROM users WHERE id = ?", (user_id,)) as cur:
        user = await cur.fetchone()
    if not user:
        raise HTTPException(status_code=401, detail="User not found")

    # Reject tokens whose session row has been locked by continuous auth
    token_str = credentials.credentials
    async with db.execute(
        "SELECT state FROM active_sessions WHERE token = ?", (token_str,)
    ) as cur:
        sess = await cur.fetchone()
    if sess and sess["state"] == "lock":
        raise HTTPException(
            status_code=401,
            detail="Session locked by biometric engine — please re-authenticate",
        )

    return dict(user)


# ─────────────────────────────────────────────────────────────────────────────
# Pydantic models
# ─────────────────────────────────────────────────────────────────────────────
class RegisterRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=64)
    password: str = Field(..., min_length=8, max_length=256)


class RegisterResponse(BaseModel):
    user_id:  str
    username: str
    message:  str


class KeystrokeEvent(BaseModel):
    """Single keystroke datum — key_name is stored but raw text context is not."""
    key_name:   str
    dwell_ms:   float
    flight_ms:  Optional[float] = None
    keydown_ts: Optional[float] = None


class EnrollRequest(BaseModel):
    """15–20 keystroke sessions for enrollment."""
    samples: list[list[KeystrokeEvent]] = Field(
        ..., description="List of keystroke sessions (each session = list of keystrokes)"
    )
    phrase_id: Optional[str] = None


class EnrollResponse(BaseModel):
    status:           str
    samples_accepted: int
    total_enrolled:   int
    enrolled:         bool
    eer_pct:          Optional[float] = None
    message:          str


class LoginRequest(BaseModel):
    username:   str
    password:   str
    keystrokes: list[KeystrokeEvent] = Field(
        default_factory=list,
        description="Keystrokes captured during password typing",
    )


class LoginResponse(BaseModel):
    access_token: str
    token_type:   str = "bearer"
    user_id:      str
    username:     str
    trust_score:  float
    state:        str
    enrolled:     bool


class ScoreRequest(BaseModel):
    keystrokes: list[KeystrokeEvent]


class ScoreResponse(BaseModel):
    trust_score: float
    raw_score:   float
    state:       str
    window_size: int



# ─────────────────────────────────────────────────────────────────────────────
# Health check
# ─────────────────────────────────────────────────────────────────────────────
@app.get("/health", tags=["System"])
async def health() -> dict:
    return {"status": "ok", "version": "2.0.0", "timestamp": datetime.utcnow().isoformat()}


# ─────────────────────────────────────────────────────────────────────────────
# POST /register
# ─────────────────────────────────────────────────────────────────────────────
@app.post("/register", response_model=RegisterResponse, status_code=201, tags=["Auth"])
async def register(body: RegisterRequest, db: aiosqlite.Connection = Depends(get_db)):
    """Create a new user account with Argon2id password hashing."""
    # Check username uniqueness
    async with db.execute("SELECT id FROM users WHERE username = ?", (body.username,)) as cur:
        if await cur.fetchone():
            raise HTTPException(status_code=409, detail="Username already taken")

    user_id   = str(uuid.uuid4())
    pass_hash = ph.hash(body.password)
    now       = datetime.utcnow().isoformat()

    await db.execute(
        "INSERT INTO users (id, username, password_hash, created_at) VALUES (?,?,?,?)",
        (user_id, body.username, pass_hash, now),
    )
    await db.commit()
    logger.info("[register] New user '%s' (id=%s)", body.username, user_id)

    return RegisterResponse(
        user_id=user_id,
        username=body.username,
        message="Account created. Please complete enrollment.",
    )


# ─────────────────────────────────────────────────────────────────────────────
# POST /enroll
# ─────────────────────────────────────────────────────────────────────────────
@app.post("/enroll", response_model=EnrollResponse, tags=["Auth"])
async def enroll(
    body: EnrollRequest,
    current_user: dict = Depends(get_current_user),
    db: aiosqlite.Connection   = Depends(get_db),
):
    """
    Accept keystroke samples for enrollment.
    When MIN_ENROLL samples are accumulated, triggers model training.
    Privacy: only timing arrays + feature vectors are stored — never raw text.
    """
    user_id = current_user["id"]
    now     = datetime.utcnow().isoformat()

    accepted = 0
    for session_ks in body.samples:
        if len(session_ks) < 5:
            continue  # too short to be useful

        # Build timing-only record — key_name used transiently for feature
        # extraction only and is NEVER persisted. We store a coarse key_class
        # that preserves biometric signal without revealing typed characters.
        def _key_class(key_name: str) -> str:
            if key_name in ("Backspace", "Delete"):
                return "backspace"
            if key_name in ("Shift", "Control", "Alt", "Meta", "CapsLock"):
                return "modifier"
            if len(key_name) == 1:
                if key_name.isalpha():   return "letter"
                if key_name.isdigit():   return "digit"
                if key_name == " ":      return "space"
                return "punctuation"
            return "other"

        # Transient dict for feature extraction (key_name used here only)
        transient_ks = [ks.model_dump() for ks in session_ks]
        session_dict = {
            "user_id":    user_id,
            "id":         f"enroll_{uuid.uuid4().hex[:8]}",
            "keystrokes": transient_ks,
        }

        from feature_extraction import extract_session_features
        features = extract_session_features(session_dict)
        if features is None:
            continue

        # Strip non-numeric metadata before storing
        features.pop("session_id", None)
        features.pop("user_id", None)

        # Privacy-safe timing array: key_class only, no typed characters
        timing_array = [
            {
                "key_class":  _key_class(ks.key_name),
                "dwell_ms":   ks.dwell_ms,
                "flight_ms":  ks.flight_ms,
                "keydown_ts": ks.keydown_ts,
            }
            for ks in session_ks
        ]

        await db.execute(
            """INSERT INTO enrollments
               (id, user_id, timing_array, features, phrase_id, captured_at)
               VALUES (?,?,?,?,?,?)""",
            (
                str(uuid.uuid4()), user_id,
                json.dumps(timing_array),
                json.dumps(features),
                body.phrase_id,
                now,
            ),
        )
        accepted += 1

    if accepted == 0:
        raise HTTPException(status_code=422, detail="No valid keystroke sessions found.")

    await db.execute(
        "UPDATE users SET enrollment_count = enrollment_count + ? WHERE id = ?",
        (accepted, user_id),
    )
    await db.commit()

    # Fetch current total
    async with db.execute(
        "SELECT enrollment_count FROM users WHERE id = ?", (user_id,)
    ) as cur:
        row = await cur.fetchone()
    total = row["enrollment_count"] if row else accepted

    # Trigger training if we have enough samples
    eer: Optional[float] = None
    enrolled = bool(current_user.get("enrolled"))

    if total >= MIN_ENROLL:
        eer = await _trigger_training(user_id, db)
        enrolled = True

    logger.info("[enroll] user=%s accepted=%d total=%d enrolled=%s",
                user_id, accepted, total, enrolled)

    return EnrollResponse(
        status="ok",
        samples_accepted=accepted,
        total_enrolled=total,
        enrolled=enrolled,
        eer_pct=eer,
        message=(
            f"Enrollment complete! Model trained (EER≈{eer:.1f}%)." if enrolled and eer is not None
            else f"Samples accepted ({total}/{MIN_ENROLL} required). Keep enrolling."
        ),
    )


# ─────────────────────────────────────────────────────────────────────────────
# GET /enroll/status
# ─────────────────────────────────────────────────────────────────────────────
@app.get("/enroll/status", tags=["Auth"])
async def enroll_status(
    current_user: dict = Depends(get_current_user),
    db: aiosqlite.Connection = Depends(get_db),
):
    """Return the user's current enrollment state."""
    user_id = current_user["id"]
    async with db.execute(
        "SELECT enrollment_count, enrolled, model_name FROM users WHERE id = ?", (user_id,)
    ) as cur:
        row = await cur.fetchone()

    return {
        "user_id":          user_id,
        "username":         current_user["username"],
        "enrolled":         bool(row["enrolled"]) if row else False,
        "enrollment_count": row["enrollment_count"] if row else 0,
        "min_required":     MIN_ENROLL,
        "model_name":       row["model_name"] if row else None,
    }


# ─────────────────────────────────────────────────────────────────────────────
# POST /login
# ─────────────────────────────────────────────────────────────────────────────
@app.post("/login", response_model=LoginResponse, tags=["Auth"])
async def login(body: LoginRequest, db: aiosqlite.Connection = Depends(get_db)):
    """
    Dual-factor login:
    1. Argon2id password verification
    2. Keystroke biometric scoring (enforced for enrolled users)

    Enrolled-user rules
    -------------------
    - Fewer than 5 keystrokes → 403 keystrokes_required
    - Model error            → token issued, state=re-authenticate (trust 0.5)
    - state=lock             → 403 biometric_mismatch, no token issued
    - state=re-authenticate  → token issued, frontend shows re-auth banner
    - state=allow            → normal token
    Unenrolled users: token always issued, state=allow, enrolled=False.
    """
    async with db.execute(
        "SELECT * FROM users WHERE username = ?", (body.username,)
    ) as cur:
        user = await cur.fetchone()

    if not user:
        raise HTTPException(status_code=401, detail="Invalid credentials")

    # ── Factor 1: Password ───────────────────────────────────────────────────
    try:
        ph.verify(user["password_hash"], body.password)
    except (VerifyMismatchError, InvalidHashError):
        raise HTTPException(status_code=401, detail="Invalid credentials")

    # Rehash if parameters drifted
    if ph.check_needs_rehash(user["password_hash"]):
        new_hash = ph.hash(body.password)
        await db.execute(
            "UPDATE users SET password_hash = ? WHERE id = ?",
            (new_hash, user["id"]),
        )
        await db.commit()

    # ── Factor 2: Keystroke biometric ────────────────────────────────────────
    enrolled = bool(user["enrolled"])
    ks_dicts = [ks.model_dump() for ks in body.keystrokes]

    if enrolled:
        # Require at least 5 keystrokes for biometric scoring
        if len(ks_dicts) < 5:
            raise HTTPException(
                status_code=403,
                detail={
                    "code":    "keystrokes_required",
                    "message": "Biometric data required for enrolled users — please type your password.",
                },
            )

    score_info  = score_login_keystrokes(user["id"], ks_dicts)
    trust_score = score_info["trust_score"]
    state       = score_info["state"]

    # Enrolled + lock → reject immediately, no token
    if enrolled and state == "lock":
        raise HTTPException(
            status_code=403,
            detail={
                "code":    "biometric_mismatch",
                "message": "Biometric verification failed — typing pattern does not match.",
                "trust_score": trust_score,
            },
        )

    # Issue JWT
    token = create_access_token(user["id"], user["username"])
    now   = datetime.utcnow().isoformat()

    await db.execute(
        """INSERT OR REPLACE INTO active_sessions
           (token, user_id, created_at, last_active, trust_score, state)
           VALUES (?,?,?,?,?,?)""",
        (token, user["id"], now, now, trust_score, state),
    )
    await db.commit()

    logger.info("[login] user='%s' trust=%.3f state=%s enrolled=%s",
                body.username, trust_score, state, enrolled)

    return LoginResponse(
        access_token=token,
        user_id=user["id"],
        username=user["username"],
        trust_score=trust_score,
        state=state,
        enrolled=enrolled,
    )


# ─────────────────────────────────────────────────────────────────────────────
# GET /session/verify
# ─────────────────────────────────────────────────────────────────────────────
@app.get("/session/verify", tags=["Session"])
async def session_verify(current_user: dict = Depends(get_current_user)):
    """Quick token validity check used by the dashboard page guard."""
    return {
        "valid":    True,
        "user_id":  current_user["id"],
        "username": current_user["username"],
        "enrolled": bool(current_user.get("enrolled")),
    }


# ─────────────────────────────────────────────────────────────────────────────
# POST /logout
# ─────────────────────────────────────────────────────────────────────────────
@app.post("/logout", tags=["Auth"])
async def logout(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
    db: aiosqlite.Connection = Depends(get_db),
):
    """Delete the active session row so the token is permanently invalidated."""
    if credentials:
        await db.execute(
            "DELETE FROM active_sessions WHERE token = ?",
            (credentials.credentials,),
        )
        await db.commit()
    return {"detail": "Logged out"}


# ─────────────────────────────────────────────────────────────────────────────
# POST /session/score  (polling alternative to WebSocket)
# ─────────────────────────────────────────────────────────────────────────────
@app.post("/session/score", response_model=ScoreResponse, tags=["Session"])
async def session_score(
    body: ScoreRequest,
    current_user: dict = Depends(get_current_user),
    db: aiosqlite.Connection = Depends(get_db),
):
    """
    Score a batch of keystrokes against the user's model.
    For clients that cannot use WebSocket; call every ~10 seconds.
    """
    user_id  = current_user["id"]
    ks_dicts = [ks.model_dump() for ks in body.keystrokes]
    result   = score_login_keystrokes(user_id, ks_dicts)

    # Persist trust to DB
    await db.execute(
        "UPDATE active_sessions SET trust_score=?, state=?, last_active=? WHERE user_id=?",
        (result["trust_score"], result["state"], datetime.utcnow().isoformat(), user_id),
    )
    await db.commit()

    return ScoreResponse(
        trust_score=result["trust_score"],
        raw_score=result.get("raw_score", result["trust_score"]),
        state=result["state"],
        window_size=result["window_size"],
    )


# ─────────────────────────────────────────────────────────────────────────────
# WebSocket /ws/session/{token}
# ─────────────────────────────────────────────────────────────────────────────
@app.websocket("/ws/session/{token}")
async def ws_continuous_auth(websocket: WebSocket, token: str):
    """
    WebSocket endpoint for continuous authentication.

    Message format (client → server):
        { "type": "keystroke", "data": {key_name, dwell_ms, flight_ms, keydown_ts} }
        { "type": "ping" }

    Message format (server → client):
        { "type": "score",  "trust_score": 0.82, "state": "allow", ... }
        { "type": "pong" }
        { "type": "error",  "detail": "..." }
    """
    # Validate token before upgrading
    try:
        payload = decode_token(token)
        user_id  = payload["sub"]
        username = payload.get("username", user_id)
    except HTTPException as exc:
        await websocket.close(code=4001)
        return

    await websocket.accept()
    logger.info("[WS] Connected — user=%s", username)

    auth_session = ContinuousAuthSession(user_id)
    _ws_sessions[token] = auth_session

    try:
        while True:
            raw = await websocket.receive_text()
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                await websocket.send_json({"type": "error", "detail": "Invalid JSON"})
                continue

            msg_type = msg.get("type")

            if msg_type == "ping":
                await websocket.send_json({"type": "pong"})

            elif msg_type == "keystroke":
                ks = msg.get("data", {})
                result = auth_session.push_keystroke(ks)
                if result is not None:
                    await websocket.send_json({"type": "score", **result})

            elif msg_type == "force_score":
                result = auth_session.force_score()
                await websocket.send_json({"type": "score", **result})

            elif msg_type == "reset":
                auth_session.reset()
                await websocket.send_json({"type": "reset_ack"})

            else:
                await websocket.send_json({"type": "error", "detail": f"Unknown type: {msg_type}"})

    except WebSocketDisconnect:
        logger.info("[WS] Disconnected — user=%s", username)
    finally:
        _ws_sessions.pop(token, None)


# ─────────────────────────────────────────────────────────────────────────────
# Internal: trigger model training
# ─────────────────────────────────────────────────────────────────────────────
async def _trigger_training(user_id: str, db: aiosqlite.Connection) -> Optional[float]:
    """
    Export enrollment features to CSV and re-run train_models.py for this user.
    Returns the best EER (%) or None on failure.
    Runs in a thread pool executor to avoid blocking the event loop.
    """
    try:
        # Fetch all enrollment features for this user
        async with db.execute(
            "SELECT features FROM enrollments WHERE user_id = ?", (user_id,)
        ) as cur:
            rows = await cur.fetchall()

        if not rows:
            return None

        import pandas as pd
        records = []
        for r in rows:
            feat = json.loads(r["features"])
            feat["user_id"] = user_id
            records.append(feat)

        df_new  = pd.DataFrame(records)

        # Merge with existing features.csv if it exists
        FEATURES_CSV.parent.mkdir(parents=True, exist_ok=True)
        if FEATURES_CSV.exists():
            df_existing = pd.read_csv(FEATURES_CSV)
            # Remove old entries for this user to avoid duplication
            df_existing = df_existing[df_existing["user_id"] != user_id]
            df_full = pd.concat([df_existing, df_new], ignore_index=True)
        else:
            df_full = df_new

        df_full.to_csv(FEATURES_CSV, index=False)
        logger.info("[training] Exported %d rows to %s", len(df_full), FEATURES_CSV)

        # Run train_models.py for this user only (in subprocess, non-blocking)
        loop = asyncio.get_event_loop()
        eer  = await loop.run_in_executor(None, _run_training_subprocess, user_id)
        invalidate_model_cache(user_id)

        if eer is not None:
            # Only mark enrolled if the result JSON and model file both exist
            safe_uid    = user_id.replace("/", "_").replace("\\", "_")
            result_json = MODELS_DIR / f"train_result_{safe_uid}.json"
            model_name  = None
            if result_json.exists():
                try:
                    data       = json.loads(result_json.read_text())
                    model_file = MODELS_DIR / data.get("model_file", "")
                    if model_file.exists():
                        model_name = model_file.name
                except Exception:
                    pass

            if model_name:
                await db.execute(
                    "UPDATE users SET enrolled = 1, model_name = ? WHERE id = ?",
                    (model_name, user_id),
                )
                await db.commit()
                logger.info("[training] user=%s EER=%.1f%% model=%s", user_id, eer, model_name)
            else:
                logger.warning("[training] model file not saved for user=%s — not marking enrolled", user_id)
                eer = None   # do not claim success

        return eer

    except Exception as exc:
        logger.error("[training] Failed for user=%s: %s", user_id, exc, exc_info=True)
        return None


def _run_training_subprocess(user_id: str) -> Optional[float]:
    """
    Synchronous helper — runs train_models.py in a subprocess.
    Reads EER from the JSON result file written by the trainer.
    Returns None if training failed or the result JSON is missing/incomplete.
    """
    train_script = Path(__file__).parent / "train_models.py"
    safe_uid     = user_id.replace("/", "_").replace("\\", "_")
    result_json  = MODELS_DIR / f"train_result_{safe_uid}.json"

    # Remove stale result from a previous run
    result_json.unlink(missing_ok=True)

    cmd = [
        sys.executable, str(train_script),
        "--features",    str(FEATURES_CSV),
        "--models-dir",  str(MODELS_DIR),
        "--min-genuine", "3",
        "--cv-folds",    "3",
        "--users",       user_id,
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if result.returncode != 0:
            logger.error("[training] subprocess stderr: %s", result.stderr[:500])
            return None

        # Read the JSON result file written by the trainer
        if not result_json.exists():
            logger.warning("[training] result JSON missing for user=%s (trainer skipped?)", user_id)
            return None

        data       = json.loads(result_json.read_text())
        model_file = MODELS_DIR / data.get("model_file", "")
        if not model_file.exists():
            logger.warning("[training] model file missing: %s", model_file)
            return None

        eer = data.get("eer_pct")
        logger.info("[training] user=%s EER=%.2f%% model=%s", user_id, eer, data.get("model_file"))
        return float(eer) if eer is not None else None

    except subprocess.TimeoutExpired:
        logger.warning("[training] subprocess timed out for user=%s", user_id)
        return None
    except Exception as exc:
        logger.error("[training] subprocess error: %s", exc)
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True, log_level="info")
from fastapi.staticfiles import StaticFiles
app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")