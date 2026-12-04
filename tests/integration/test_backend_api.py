from __future__ import annotations

import json
import sqlite3
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import db as backend_db
import main as backend_main

CALIBRATION_EXAMPLE = REPO_ROOT / "config" / "calibration.example.json"


def _make_synthetic_avi_bytes(tmp_dir: Path, name: str, *, frame_count: int = 10, offset: int = 0) -> bytes:
    clip_path = tmp_dir / name
    writer = cv2.VideoWriter(str(clip_path), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (160, 120))
    assert writer.isOpened()
    try:
        for idx in range(frame_count):
            frame = np.full((120, 160, 3), 40, dtype=np.uint8)
            cv2.circle(frame, (40 + idx * 6 + offset, 60 - idx * 2), 10, (25, 130, 230), -1)
            writer.write(frame)
    finally:
        writer.release()
    return clip_path.read_bytes()


def _poll_ready(client: TestClient, headers: dict[str, str], session_id: str, timeout_s: float = 15.0) -> dict:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        resp = client.get(f"/api/sessions/{session_id}", headers=headers)
        assert resp.status_code == 200, resp.text
        body = resp.json()
        if body["status"] == "ready":
            return body
        if body["status"] == "failed":
            pytest.fail(f"Session {session_id} failed: {body.get('error')}")
        time.sleep(0.05)
    pytest.fail(f"Timed out waiting for session {session_id} to reach 'ready'")


@pytest.fixture()
def isolated_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_path = tmp_path / "test_courtsense.db"
    video_dir = tmp_path / "videos"
    mesh_dir = tmp_path / "meshes"

    monkeypatch.setattr(backend_db, "DB_PATH", db_path)
    monkeypatch.setattr(backend_main, "VIDEO_DIR", video_dir)
    monkeypatch.setattr(backend_main, "MESH_DIR", mesh_dir)
    with backend_main._EPHEMERAL_LOCK:
        backend_main._EPHEMERAL_SESSIONS.clear()

    backend_db.init()
    client = TestClient(backend_main.app)
    return client, video_dir, mesh_dir, db_path


def _signup_and_headers(client: TestClient, email: str = "player@example.com") -> tuple[dict[str, str], dict]:
    resp = client.post(
        "/api/signup",
        json={
            "first_name": "Jordan",
            "last_name": "Hooper",
            "email": email,
            "password": "password123",
            "age": 22,
            "height_cm": 186.0,
            "weight_kg": 82.0,
        },
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    return {"Authorization": f"Bearer {data['access_token']}"}, data["user"]


def test_signup_login_profile_and_default_calibration(isolated_client) -> None:
    client, _, _, _ = isolated_client
    headers, user = _signup_and_headers(client)
    assert user["email"] == "player@example.com"

    login_resp = client.post(
        "/api/login",
        json={"email": "player@example.com", "password": "password123"},
    )
    assert login_resp.status_code == 200
    assert "access_token" in login_resp.json()

    me_resp = client.get("/api/me", headers=headers)
    assert me_resp.status_code == 200
    assert me_resp.json()["height_cm"] == 186.0

    patch_resp = client.patch(
        "/api/me",
        headers=headers,
        json={
            "first_name": "J",
            "last_name": "Hooper",
            "age": 23,
            "height_cm": 192.0,
            "weight_kg": 85.0,
        },
    )
    assert patch_resp.status_code == 200
    assert patch_resp.json()["height_cm"] == 192.0

    cal_resp = client.get("/api/calibration/default")
    assert cal_resp.status_code == 200
    assert cal_resp.json()["calibration_version"] == "calibration-v1"
    assert len(cal_resp.json()["cameras"]) == 3


def test_multiview_upload_history_retention_mesh_and_delete(isolated_client, tmp_path: Path) -> None:
    client, video_dir, mesh_dir, _ = isolated_client
    headers, _ = _signup_and_headers(client, email="mv@example.com")

    clip0 = _make_synthetic_avi_bytes(tmp_path, "cam0.avi", frame_count=10, offset=0)
    clip1 = _make_synthetic_avi_bytes(tmp_path, "cam1.avi", frame_count=10, offset=4)
    cal_bytes = CALIBRATION_EXAMPLE.read_bytes()

    create_resp = client.post(
        "/api/sessions",
        headers=headers,
        files=[
            ("videos", ("cam0.avi", clip0, "video/x-msvideo")),
            ("videos", ("cam1.avi", clip1, "video/x-msvideo")),
            ("calibration", ("calibration.json", cal_bytes, "application/json")),
        ],
        data={"retention": "history", "compute_boundary": "local"},
    )
    assert create_resp.status_code == 200, create_resp.text
    created = create_resp.json()
    session_id = created["session_id"]
    assert created["camera_count"] == 2

    ready = _poll_ready(client, headers, session_id)
    result = ready["result"]
    assert result["provenance"] == "mhr_multiview"
    assert result["privacy"]["anonymized"] is True
    assert result["has_mesh"] is True
    assert len(result["features"]) > 0
    assert len(result["phases"]) >= 3
    assert result["comparison"]["overall_score"] >= 0.0
    assert len(result["comparison"]["grades"]) > 0
    assert len(result["tips"]) > 0
    assert "synchronization" in result and "overall_confidence" in result["synchronization"]

    # Mesh endpoint returns valid 3D mesh + skeleton payload
    mesh_resp = client.get(f"/api/sessions/{session_id}/mesh", headers=headers)
    assert mesh_resp.status_code == 200
    mesh = mesh_resp.json()
    assert len(mesh["joints"]) == 10
    assert len(mesh["vertices"]) == 10
    assert len(mesh["faces"]) > 0
    assert len(mesh["joint_names"]) > 0

    # Video endpoint serves the anonymized preview video
    vid_resp = client.get(f"/api/sessions/{session_id}/video", headers=headers)
    assert vid_resp.status_code == 200
    assert len(vid_resp.content) > 0

    saved_videos = list(video_dir.rglob("*.*"))
    saved_meshes = list(mesh_dir.rglob("*.mesh.json"))
    assert len(saved_videos) == 1
    assert len(saved_meshes) == 1

    # DELETE /api/sessions/{id} cleans up both video and mesh files
    del_resp = client.delete(f"/api/sessions/{session_id}", headers=headers)
    assert del_resp.status_code == 200
    assert del_resp.json() == {"deleted": True}
    assert list(video_dir.rglob("*.*")) == []
    assert list(mesh_dir.rglob("*.mesh.json")) == []
    assert client.get(f"/api/sessions/{session_id}", headers=headers).status_code == 404


def test_single_video_backward_compatibility_and_delete_me(isolated_client, tmp_path: Path) -> None:
    client, video_dir, mesh_dir, _ = isolated_client
    headers, _ = _signup_and_headers(client, email="single@example.com")

    clip = _make_synthetic_avi_bytes(tmp_path, "single.avi", frame_count=8)
    resp = client.post(
        "/api/sessions",
        headers=headers,
        files={"video": ("single.avi", clip, "video/x-msvideo")},
    )
    assert resp.status_code == 200, resp.text
    session_id = resp.json()["session_id"]

    ready = _poll_ready(client, headers, session_id)
    result = ready["result"]
    assert result["provenance"] == "sam3d_single_view"
    assert result["privacy"]["anonymized"] is True
    assert result["has_mesh"] is True
    assert len(result["tips"]) > 0

    mesh_resp = client.get(f"/api/sessions/{session_id}/mesh", headers=headers)
    assert mesh_resp.status_code == 200
    assert len(mesh_resp.json()["joints"]) == 8

    assert len(list(video_dir.rglob("*.*"))) == 1
    assert len(list(mesh_dir.rglob("*.mesh.json"))) == 1

    # DELETE /api/me cleans up all user files and sessions
    del_me = client.delete("/api/me", headers=headers)
    assert del_me.status_code == 200
    assert list(video_dir.rglob("*.*")) == []
    assert list(mesh_dir.rglob("*.mesh.json")) == []


def test_retention_none_writes_zero_files_and_serves_ephemeral_mesh(isolated_client, tmp_path: Path) -> None:
    client, video_dir, mesh_dir, _ = isolated_client
    headers, _ = _signup_and_headers(client, email="ephemeral@example.com")

    clip0 = _make_synthetic_avi_bytes(tmp_path, "e0.avi", frame_count=8, offset=0)
    clip1 = _make_synthetic_avi_bytes(tmp_path, "e1.avi", frame_count=8, offset=3)

    create_resp = client.post(
        "/api/sessions",
        headers=headers,
        files=[
            ("videos", ("e0.avi", clip0, "video/x-msvideo")),
            ("videos", ("e1.avi", clip1, "video/x-msvideo")),
        ],
        data={"retention": "none", "compute_boundary": "remote_gpu"},
    )
    assert create_resp.status_code == 200, create_resp.text
    session_id = create_resp.json()["session_id"]

    ready = _poll_ready(client, headers, session_id)
    assert ready["retention"] == "none"
    assert ready["result"]["privacy"]["anonymized"] is True
    assert ready["result"]["has_mesh"] is True

    # Mesh works from memory; video is not retained
    mesh_resp = client.get(f"/api/sessions/{session_id}/mesh", headers=headers)
    assert mesh_resp.status_code == 200
    assert len(mesh_resp.json()["joints"]) == 8
    assert client.get(f"/api/sessions/{session_id}/video", headers=headers).status_code == 404

    # Zero files persisted to VIDEO_DIR or MESH_DIR, and not saved in history
    assert not video_dir.exists() or list(video_dir.rglob("*")) == []
    assert not mesh_dir.exists() or list(mesh_dir.rglob("*")) == []
    assert client.get("/api/sessions", headers=headers).json() == []


def test_db_init_migrates_legacy_sessions_table(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    legacy_db = tmp_path / "legacy.db"
    conn = sqlite3.connect(legacy_db)
    conn.executescript(
        """
        CREATE TABLE users (
            user_id TEXT PRIMARY KEY,
            email TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL,
            first_name TEXT NOT NULL,
            last_name TEXT NOT NULL,
            age INTEGER NOT NULL,
            height_cm REAL NOT NULL,
            weight_kg REAL NOT NULL
        );
        CREATE TABLE sessions (
            session_id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            retention TEXT NOT NULL,
            status TEXT NOT NULL,
            video_name TEXT,
            video_path TEXT,
            error TEXT,
            result_json TEXT,
            checksum TEXT,
            created_at TEXT NOT NULL
        );
        """
    )
    conn.close()

    monkeypatch.setattr(backend_db, "DB_PATH", legacy_db)
    backend_db.init()

    with backend_db.connect() as db_conn:
        cols = {row["name"] for row in db_conn.execute("PRAGMA table_info(sessions)").fetchall()}
    assert {"mesh_path", "compute_boundary", "camera_count"}.issubset(cols)
