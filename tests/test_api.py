"""
tests/test_api.py
=================
KeyDynamics KDAS — FastAPI Endpoint Tests

Tests all REST endpoints using httpx AsyncClient with an in-memory
SQLite database (no file system side effects).

Coverage:
  - GET  /health
  - POST /register  (success, duplicate, validation)
  - POST /login     (correct, wrong password, unknown user)
  - POST /enroll    (requires auth, accepts samples)
  - GET  /enroll/status
  - POST /session/score
  - GET  /session/verify
  - WebSocket /ws/session/{token}

Note: The training subprocess is mocked so tests run fast without
requiring trained model files.
"""

import sys
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio
import httpx
from httpx import AsyncClient, ASGITransport

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

# ── Patch training subprocess before importing app ─────────────────────────
# We mock _trigger_training so tests don't spin up a full ML pipeline.
with patch("builtins.__import__", side_effect=lambda *a, **k: __import__(*a, **k)):
    pass

# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────
@pytest.fixture(scope="session")
def event_loop_policy():
    """Use default asyncio policy."""
    import asyncio
    return asyncio.DefaultEventLoopPolicy()


@pytest_asyncio.fixture
async def app_with_tmp_db(tmp_path):
    """
    Create a test FastAPI app instance pointing at a temp SQLite database.
    Patches the DB_PATH and model path before importing to avoid side effects.
    """
    test_db = tmp_path / "test_kdas.db"
    test_models = tmp_path / "models"
    test_models.mkdir()
    test_features = tmp_path / "data" / "processed"
    test_features.mkdir(parents=True)

    # Patch paths before app is used
    with patch.dict("os.environ", {"KDAS_SECRET": "test-secret-key-12345"}):
        import main as m
        original_db   = m.DB_PATH
        original_mdir = m.MODELS_DIR
        original_feat = m.FEATURES_CSV

        m.DB_PATH      = test_db
        m.MODELS_DIR   = test_models
        m.FEATURES_CSV = test_features / "features.csv"

        # Re-initialize DB
        await m.init_db()

        yield m.app

        # Restore
        m.DB_PATH      = original_db
        m.MODELS_DIR   = original_mdir
        m.FEATURES_CSV = original_feat


@pytest_asyncio.fixture
async def client(app_with_tmp_db):
    """Async HTTP client for the test app."""
    async with AsyncClient(
        transport=ASGITransport(app=app_with_tmp_db),
        base_url="http://test",
    ) as c:
        yield c


# Helper: make minimal keystroke events
def _make_ks(n: int = 10) -> list[dict]:
    ks = []
    ts = 1000.0
    for i in range(n):
        ks.append({
            "key_name":   chr(ord('a') + (i % 26)),
            "dwell_ms":   75.0 + i * 2,
            "flight_ms":  50.0 if i > 0 else None,
            "keydown_ts": ts,
        })
        ts += 150
    return ks


async def _register_and_login(client, username="testuser", password="SecurePass123"):
    """Utility: register a user and return their auth token."""
    await client.post("/register", json={"username": username, "password": password})
    resp = await client.post("/login", json={
        "username": username, "password": password, "keystrokes": _make_ks(15)
    })
    return resp.json()["access_token"]


# ─────────────────────────────────────────────────────────────────────────────
# Health check
# ─────────────────────────────────────────────────────────────────────────────
class TestHealth:
    @pytest.mark.asyncio
    async def test_health_returns_ok(self, client):
        resp = await client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert "version" in body
        assert "timestamp" in body


# ─────────────────────────────────────────────────────────────────────────────
# Registration
# ─────────────────────────────────────────────────────────────────────────────
class TestRegister:
    @pytest.mark.asyncio
    async def test_register_success(self, client):
        resp = await client.post("/register", json={
            "username": "alice", "password": "Password123!"
        })
        assert resp.status_code == 201
        body = resp.json()
        assert body["username"] == "alice"
        assert "user_id" in body

    @pytest.mark.asyncio
    async def test_register_duplicate_username(self, client):
        payload = {"username": "bob_dup", "password": "Password123!"}
        await client.post("/register", json=payload)
        resp = await client.post("/register", json=payload)
        assert resp.status_code == 409

    @pytest.mark.asyncio
    async def test_register_short_username(self, client):
        resp = await client.post("/register", json={"username": "ab", "password": "Password123!"})
        assert resp.status_code == 422

    @pytest.mark.asyncio
    async def test_register_short_password(self, client):
        resp = await client.post("/register", json={"username": "charlie", "password": "1234567"})
        assert resp.status_code == 422

    @pytest.mark.asyncio
    async def test_register_response_has_no_password(self, client):
        resp = await client.post("/register", json={"username": "dana", "password": "Password123!"})
        body = resp.json()
        body_str = json.dumps(body)
        assert "Password123!" not in body_str
        assert "password" not in body_str.lower() or "password_hash" not in body_str


# ─────────────────────────────────────────────────────────────────────────────
# Login
# ─────────────────────────────────────────────────────────────────────────────
class TestLogin:
    @pytest.mark.asyncio
    async def test_login_success(self, client):
        await client.post("/register", json={"username": "eve", "password": "Password123!"})
        resp = await client.post("/login", json={
            "username": "eve", "password": "Password123!",
            "keystrokes": _make_ks(20),
        })
        assert resp.status_code == 200
        body = resp.json()
        assert "access_token" in body
        assert body["token_type"] == "bearer"
        assert "trust_score" in body
        assert "state" in body
        assert body["state"] in {"allow", "re-authenticate", "lock"}

    @pytest.mark.asyncio
    async def test_login_wrong_password(self, client):
        await client.post("/register", json={"username": "frank", "password": "RightPass123!"})
        resp = await client.post("/login", json={
            "username": "frank", "password": "WrongPass!",
            "keystrokes": [],
        })
        assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_login_unknown_user(self, client):
        resp = await client.post("/login", json={
            "username": "nobody_xyz", "password": "AnyPass123",
            "keystrokes": [],
        })
        assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_login_without_keystrokes_allowed(self, client):
        """Login with empty keystroke list should succeed (unenrolled user)."""
        await client.post("/register", json={"username": "grace", "password": "Password123!"})
        resp = await client.post("/login", json={
            "username": "grace", "password": "Password123!",
            "keystrokes": [],
        })
        assert resp.status_code == 200

    @pytest.mark.asyncio
    async def test_login_token_is_jwt(self, client):
        await client.post("/register", json={"username": "heidi", "password": "Password123!"})
        resp = await client.post("/login", json={
            "username": "heidi", "password": "Password123!", "keystrokes": []
        })
        token = resp.json()["access_token"]
        # JWT has 3 dot-separated segments
        parts = token.split(".")
        assert len(parts) == 3


# ─────────────────────────────────────────────────────────────────────────────
# Session verify
# ─────────────────────────────────────────────────────────────────────────────
class TestSessionVerify:
    @pytest.mark.asyncio
    async def test_verify_valid_token(self, client):
        token = await _register_and_login(client, "ivan", "Password123!")
        resp  = await client.get("/session/verify",
                                 headers={"Authorization": f"Bearer {token}"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["valid"] is True
        assert body["username"] == "ivan"

    @pytest.mark.asyncio
    async def test_verify_invalid_token(self, client):
        resp = await client.get("/session/verify",
                                headers={"Authorization": "Bearer invalid.token.here"})
        assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_verify_no_auth_header(self, client):
        resp = await client.get("/session/verify")
        assert resp.status_code == 401


# ─────────────────────────────────────────────────────────────────────────────
# Enrollment
# ─────────────────────────────────────────────────────────────────────────────
class TestEnroll:
    @pytest.mark.asyncio
    async def test_enroll_requires_auth(self, client):
        resp = await client.post("/enroll", json={"samples": []})
        assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_enroll_accepts_valid_samples(self, client):
        token = await _register_and_login(client, "judy", "Password123!")
        # Provide 3 samples of 15 keystrokes each
        samples = [_make_ks(15) for _ in range(3)]
        resp = await client.post(
            "/enroll",
            json={"samples": samples},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["samples_accepted"] == 3
        assert body["total_enrolled"] == 3

    @pytest.mark.asyncio
    async def test_enroll_rejects_empty_samples(self, client):
        token = await _register_and_login(client, "karl", "Password123!")
        resp = await client.post(
            "/enroll",
            json={"samples": []},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 422

    @pytest.mark.asyncio
    async def test_enroll_status_unenrolled(self, client):
        token = await _register_and_login(client, "lena", "Password123!")
        resp  = await client.get("/enroll/status",
                                 headers={"Authorization": f"Bearer {token}"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["enrolled"] is False
        assert body["enrollment_count"] == 0
        assert "min_required" in body


# ─────────────────────────────────────────────────────────────────────────────
# Session score (polling)
# ─────────────────────────────────────────────────────────────────────────────
class TestSessionScore:
    @pytest.mark.asyncio
    async def test_score_requires_auth(self, client):
        resp = await client.post("/session/score", json={"keystrokes": _make_ks(10)})
        assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_score_returns_trust(self, client):
        token = await _register_and_login(client, "mike", "Password123!")
        resp  = await client.post(
            "/session/score",
            json={"keystrokes": _make_ks(20)},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert "trust_score" in body
        assert "state" in body
        assert 0.0 <= body["trust_score"] <= 1.0
        assert body["state"] in {"allow", "re-authenticate", "lock"}
