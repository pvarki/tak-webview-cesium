# Regression tests for expired-certificate renewal sessions.
from __future__ import annotations

import types
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives.serialization import BestAvailableEncryption, pkcs12
from cryptography.x509.oid import NameOID
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app import auth as auth_module
from app import main as main_mod
from app.auth import AuthManager
from app.main import app
from app.tak_client import Identity
from app.users import UserAccount, uid_for_username

# pylint: disable=redefined-outer-name

PASSWORD = "long-enough-pass"


class _DummyClient:
    def __init__(self, username: str, started: list[str]) -> None:
        self.username = username
        self._started = started
        self.is_running = False
        self.identity: Identity | None = None

    async def start(self) -> None:
        self.is_running = True
        self._started.append(self.username)

    async def update_config(
        self, callsign: str, color: str, role: str
    ) -> None:  # pragma: no cover - not needed here
        pass

    async def stop(self) -> None:
        self.is_running = False


class _DummyPool:
    def __init__(self) -> None:
        self.clients: dict[tuple[str, str], _DummyClient] = {}
        self.started: list[str] = []

    def client(self, server: str, username: str, identity: Identity) -> _DummyClient:
        key = (server, username)
        client = self.clients.get(key)
        if client is None:
            client = _DummyClient(username, self.started)
            self.clients[key] = client
        client.identity = identity
        return client

    def client_for(self, username: str) -> _DummyClient | None:
        for (_server, user), client in self.clients.items():
            if user == username:
                return client
        return None

    def is_running(self, username: str) -> bool:
        client = self.client_for(username)
        return bool(client and client.is_running)

    async def stop_user(self, username: str) -> None:
        pass

    async def stop_all(self) -> None:
        pass


def _make_cert_pem(username: str, *, expired: bool) -> bytes:
    now = datetime.now(UTC)
    if expired:
        not_before = now - timedelta(days=10)
        not_after = now - timedelta(days=1)
    else:
        not_before = now - timedelta(days=1)
        not_after = now + timedelta(days=30)
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = issuer = x509.Name(
        [x509.NameAttribute(NameOID.COMMON_NAME, username)]
    )
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(not_before)
        .not_valid_after(not_after)
        .sign(key, hashes.SHA256())
    )
    return cert.public_bytes(serialization.Encoding.PEM)


def _make_p12(username: str, *, expired: bool) -> bytes:
    now = datetime.now(UTC)
    if expired:
        not_before = now - timedelta(days=10)
        not_after = now - timedelta(days=1)
    else:
        not_before = now - timedelta(days=1)
        not_after = now + timedelta(days=30)
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = issuer = x509.Name(
        [x509.NameAttribute(NameOID.COMMON_NAME, username)]
    )
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(not_before)
        .not_valid_after(not_after)
        .sign(key, hashes.SHA256())
    )
    return pkcs12.serialize_key_and_certificates(
        username.encode("utf-8"),
        key,
        cert,
        None,
        BestAvailableEncryption(PASSWORD.encode("utf-8")),
    )


def _seed_user(manager: AuthManager, username: str, *, expired: bool) -> None:
    pw_hash, salt = manager.registry.hash_password(PASSWORD)
    manager.registry.save_account(
        UserAccount(
            username=username,
            pw_hash=pw_hash,
            salt=salt,
            server="tak.example.com",
            uid=uid_for_username(username),
        )
    )
    manager.registry.save_cert(
        username, _make_cert_pem(username, expired=expired)
    )


@pytest.fixture
def renewal_env(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> tuple[AuthManager, _DummyPool]:
    fake_settings = types.SimpleNamespace(
        ephemeral_dir=str(tmp_path),
        ephemeral_creds="creds.json",
        ephemeral_cert="cert.pem",
        ephemeral_key="cert.key",
        ephemeral_ca="ca.pem",
        force_server=None,
        tak_uid=None,
        tak_callsign_input="",
        tak_color="",
        tak_role="",
    )
    monkeypatch.setattr(auth_module, "settings", fake_settings)
    manager = AuthManager()
    monkeypatch.setattr(main_mod, "auth_manager", manager)
    pool = _DummyPool()
    monkeypatch.setattr(main_mod, "pool", pool)
    return manager, pool


def test_expired_cert_login_allows_renewal_without_wiping(
    renewal_env: tuple[AuthManager, _DummyPool],
) -> None:
    manager, pool = renewal_env
    _seed_user(manager, "alice", expired=True)

    with TestClient(app) as tc:
        resp = tc.post(
            "/api/auth/login",
            json={"username": "alice", "password": PASSWORD},
        )
        assert resp.status_code == 200, resp.text
        assert resp.json()["renewalRequired"] is True

        # The account and certificate stay on disk, and no TAK user is active.
        assert manager.is_user_enrolled("alice") is True
        assert manager.registry.load_cert("alice") is not None
        assert manager.active_user is None

        status = tc.get("/api/auth/status").json()
        assert status["authenticated"] is True
        assert status["renewalRequired"] is True
        assert status["cert"]["status"] == "expired"

        # Non-renewal endpoints and the websocket are blocked.
        cfg_resp = tc.post(
            "/api/messaging/config",
            json={"callsign": "ALPHA", "color": "Cyan", "role": "Team Member"},
        )
        assert cfg_resp.status_code == 403
        assert pool.started == []
        assert pool.client_for("alice") is None
        assert tc.get("/api/channels").status_code == 403
        assert (
            tc.post("/api/messaging/location", json={"lat": 1, "lon": 2}).status_code
            == 403
        )
        with tc.websocket_connect("/ws") as ws:
            with pytest.raises(WebSocketDisconnect) as exc:
                ws.receive_text()
        assert exc.value.code == 4003


def test_expired_cert_wrong_password_does_not_wipe_account(
    renewal_env: tuple[AuthManager, _DummyPool],
) -> None:
    manager, _pool = renewal_env
    _seed_user(manager, "alice", expired=True)

    with TestClient(app) as tc:
        resp = tc.post(
            "/api/auth/login",
            json={"username": "alice", "password": "wrong-password"},
        )
    assert resp.status_code == 401
    assert resp.json()["detail"] == "Invalid credentials"
    assert manager.is_user_enrolled("alice") is True
    assert manager.registry.load_cert("alice") is not None


def test_valid_replacement_cert_restores_normal_operation(
    renewal_env: tuple[AuthManager, _DummyPool],
) -> None:
    manager, pool = renewal_env
    _seed_user(manager, "alice", expired=True)
    replacement = _make_p12("alice", expired=False)

    with TestClient(app) as tc:
        login = tc.post(
            "/api/auth/login",
            json={"username": "alice", "password": PASSWORD},
        )
        assert login.status_code == 200
        assert login.json()["renewalRequired"] is True

        upload = tc.post(
            "/api/auth/upload-p12",
            files={"file": ("replacement.p12", replacement, "application/x-pkcs12")},
            data={"password": PASSWORD, "server": "tak.example.com"},
        )
        assert upload.status_code == 200, upload.text
        assert upload.json().get("renewalRequired") is not True

        status = tc.get("/api/auth/status").json()
        assert status["authenticated"] is True
        assert status["renewalRequired"] is False
        assert status["cert"]["status"] != "expired"
        assert manager.is_user_enrolled("alice") is True

        # Normal operation is restored: messaging config is accepted and the
        # TAK client starts.
        cfg_resp = tc.post(
            "/api/messaging/config",
            json={"callsign": "ALPHA", "color": "Cyan", "role": "Team Member"},
        )
        assert cfg_resp.status_code == 200, cfg_resp.text
        assert pool.started == ["alice"]


@pytest.mark.asyncio
async def test_start_user_client_refuses_expired_cert(
    renewal_env: tuple[AuthManager, _DummyPool],
) -> None:
    manager, pool = renewal_env
    _seed_user(manager, "alice", expired=True)
    main_mod.messaging_config["alice"] = {
        "callsign": "ALPHA",
        "color": "Cyan",
        "role": "Team Member",
    }

    await main_mod._start_user_client("alice")

    assert pool.client_for("alice") is None
    assert pool.started == []
