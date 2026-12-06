from pathlib import Path
import threading
import time
import pytest
from fastapi.testclient import TestClient
from backend import jobs, storage
from backend.app import app


def test_cancellation_prevents_partial_publish_and_allows_retry(tmp_path, monkeypatch):
    fixture = Path("runtime/london/001")
    if not fixture.exists():
        pytest.skip("Yerel London çekimleri gerekiyor.")
    monkeypatch.setattr(storage, "ROOT", tmp_path)
    original = jobs.reconstruct_into
    entered, release = threading.Event(), threading.Event()

    def pause(directory, options, progress):
        entered.set()
        assert release.wait(5)
        progress(0.3, "İptal kontrolü")

    with TestClient(app) as client:
        sid = client.post("/api/sessions", json={"name": "İptal denemesi"}).json()["id"]
        other = client.post("/api/sessions", json={"name": "Ayrı kişi"}).json()["id"]
        for slot in ("front", "right45", "left45"):
            with (fixture / (slot + ".jpg")).open("rb") as photo:
                assert client.post(
                    "/api/validate",
                    data={"session_id": sid, "slot": slot},
                    files={"file": ("capture.jpg", photo, "image/jpeg")},
                ).json()["valid"]
        monkeypatch.setattr(jobs, "reconstruct_into", pause)
        build = {"session_id": sid}
        jid = client.post("/api/reconstruct", json=build).json()["id"]
        assert entered.wait(3)
        assert client.post("/api/reconstruct", json=build).status_code == 422
        assert client.delete("/api/sessions/" + sid).status_code == 409
        assert client.post("/api/reconstruct", json={"session_id": other}).status_code == 422
        client.post("/api/jobs/" + jid + "/cancel").raise_for_status()
        release.set()
        for _ in range(100):
            status = client.get("/api/jobs/" + jid).json()
            if status["status"] == "cancelled":
                break
            time.sleep(0.02)
        assert status["status"] == "cancelled"
        assert client.get("/api/sessions/" + sid).json()["model_id"] is None
        assert not list((tmp_path / sid / "models").glob("*/manifest.json"))
        monkeypatch.setattr(jobs, "reconstruct_into", original)
        jid = client.post("/api/reconstruct", json=build).json()["id"]
        for _ in range(220):
            job = client.get("/api/jobs/" + jid).json()
            if job["status"] in ("complete", "failed"):
                break
            time.sleep(0.04)
        assert job["status"] == "complete"
        assert not client.get("/api/sessions/" + other).json()["sources"]
        assert "Model hazır" in client.get("/api/jobs/" + jid + "/events").text
        mid = job["model_id"]
        path = "/api/models/" + mid
        before = client.get(path).json()
        bad = client.post(
            path + "/landmarks", json={"landmarks": {"nasion": before["landmarks"]["glabella"]}}
        )
        assert bad.status_code == 422
        assert client.get(path).json()["landmarks"] == before["landmarks"]
