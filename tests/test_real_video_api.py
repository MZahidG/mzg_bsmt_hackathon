"""Integration regression for a continuous licensed clip and stills from a second take."""

import time
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_separate_takes_video_reaches_glb(tmp_path, monkeypatch):
    from backend import storage
    from backend.app import app

    data = ROOT / "runtime/validation/head_motion"
    slots = {
        "front": "front.jpg",
        "right45": "right45.jpg",
        "left45": "left45.jpg",
        "video": "rotation.mp4",
    }
    if not all((data / filename).exists() for filename in slots.values()):
        pytest.skip("İzinli test girdilerini benchmarks.real_video ile hazırlayın.")
    monkeypatch.setattr(storage, "ROOT", tmp_path)
    with TestClient(app) as client:
        sid = (
            client.post("/api/sessions", json={"name": "Gerçek video testi"})
            .raise_for_status()
            .json()["id"]
        )
        for slot, filename in slots.items():
            mime = "video/mp4" if slot == "video" else "image/jpeg"
            with (data / filename).open("rb") as stream:
                response = client.post(
                    "/api/validate",
                    data={"session_id": sid, "slot": slot},
                    files={"file": (filename, stream, mime)},
                ).raise_for_status()
            assert response.json()["valid"], response.json()
        job_id = (
            client.post("/api/reconstruct", json={"session_id": sid, "engine": "fast"})
            .raise_for_status()
            .json()["id"]
        )
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            job = client.get(f"/api/jobs/{job_id}").raise_for_status().json()
            if job["status"] in ("complete", "failed", "cancelled"):
                break
            time.sleep(0.08)
        assert job["status"] == "complete", job
        mid = job["model_id"]
        meta = client.get(f"/api/models/{mid}").raise_for_status().json()["meta"]
        video = [camera for camera in meta["cameras"] if camera["source"] == "video"]
        assert 0 < len(video) == meta["video_frames_used"] == len(meta["selected_video_frames"])
        assert sum(cam["texture_contribution_fraction"] for cam in video) > 0
        glb = client.post(f"/api/models/{mid}/export", json={"format": "original_glb", "parameters": {}})
        assert glb.raise_for_status().content[:4] == b"glTF"
