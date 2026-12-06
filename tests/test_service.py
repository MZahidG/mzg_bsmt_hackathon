import io
import time
import zipfile
from pathlib import Path

import numpy as np
import pytest
import trimesh
from fastapi.testclient import TestClient
from backend.app import app
from backend import storage
from calibration import card_ipd


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "ROOT", tmp_path)
    with TestClient(app) as c:
        yield c


def checked(response):
    assert response.status_code == 200, response.text[:500]
    return response.json()


def test_invalid_upload_cannot_start(client):
    sid = checked(client.post("/api/sessions", json={"name": "Test"}))["id"]
    bad = checked(
        client.post(
            "/api/validate",
            data={"session_id": sid, "slot": "front"},
            files={"file": ("face.png", b"bad", "image/png")},
        )
    )
    assert not bad["valid"] and bad["issues"]
    assert client.post("/api/reconstruct", json={"session_id": sid}).status_code == 422
    assert (
        client.post(
            "/api/sessions", json={"name": "Unsafe"}, headers={"Origin": "https://external.example"}
        ).status_code
        == 403
    )
    assert client.delete("/api/sessions/" + sid).status_code == 204
    assert not list(storage.ROOT.iterdir())


def test_actual_photo_api_roundtrip(client):
    directory = Path("runtime/london/001")
    if not directory.exists():
        pytest.skip("Yerel ve izinli London fixture indirilmedi.")
    sid = checked(client.post("/api/sessions", json={"name": "Teknik doğrulama"}))["id"]
    for slot in ["front", "right45", "left45"]:
        reply = checked(
            client.post(
                "/api/validate",
                data={"session_id": sid, "slot": slot},
                files={
                    "file": (slot + ".jpg", (directory / (slot + ".jpg")).read_bytes(), "image/jpeg")
                },
            )
        )
        assert reply["valid"], reply
    jid = checked(
        client.post(
            "/api/reconstruct",
            json={"session_id": sid, "texture_size": 1024, "engine": "fast", "ipd_mm": 64},
        )
    )["id"]
    for _ in range(200):
        job = checked(client.get("/api/jobs/" + jid))
        if job["status"] in ("complete", "failed"):
            break
        time.sleep(0.05)
    assert job["status"] == "complete", job
    mid = job["model_id"]
    route = "/api/models/" + mid
    m = checked(client.get(route))
    assert len(m["tools"]) == 12 and m["meta"]["calibration"]["reference_mm"] == 64
    assert {v["slot"] for v in m["meta"]["photo_views"]} == {"front", "right45", "left45"}
    for view in m["meta"]["photo_views"]:
        assert np.linalg.norm(view["direction"]) == pytest.approx(1)
        assert client.get(view["url"]).content.startswith(b"\x89PNG")
    assert client.get(m["meta"]["photo_view_coverage"]).content.startswith(b"\x89PNG")
    assert checked(client.post(route + "/upgrade-appearance"))["id"] == mid
    original = client.post(route + "/export", json={"format": "original_glb"}).content
    params = {"projection": 2, "base_width": -1.5, "rotation": 5}
    after = checked(client.post(route + "/deform", json={"parameters": params}))
    assert np.linalg.norm(np.asarray(after["vertices"])[4] - np.asarray(m["vertices"])[4]) > 0.1
    exported = client.post(route + "/export", json={"format": "glb", "parameters": params})
    geom = trimesh.load(io.BytesIO(exported.content), file_type="glb", force="mesh", process=False)
    assert np.allclose(geom.vertices * 1000, after["vertices"], atol=0.00005)
    assert geom.visual.material.baseColorTexture.size == (1024, 1024)
    assert (
        client.post(route + "/export", json={"format": "original_glb", "parameters": params}).content
        == original
    )
    report = checked(client.post(route + "/export", json={"format": "json", "parameters": params}))
    assert report["model_id"] == mid and report["parameters"] == params
    assert report["measurements"]["after"] != report["measurements"]["before"]
    rim = report["measurements"]
    for key in ("nostril_length_left", "nostril_length_right"):
        definition = next(d for d in rim["definitions"] if d["key"] == key)
        for label, surface in (("before", m["vertices"]), ("after", after["vertices"])):
            a, b = [np.array(p["weights"]) @ np.asarray(surface)[p["vertices"]] for p in definition["samples"]]
            assert np.linalg.norm(b - a) == pytest.approx(rim[label][key])
    assert np.allclose(
        checked(client.post(route + "/deform", json={"parameters": report["parameters"]}))["vertices"],
        after["vertices"],
    )
    z = zipfile.ZipFile(
        io.BytesIO(client.post(route + "/export", json={"format": "obj", "parameters": params}).content)
    )
    assert {"face.obj", "face.mtl", "texture.png"} == set(z.namelist())
    assert client.post(
        route + "/export", json={"format": "pdf", "parameters": params}
    ).content.startswith(b"%PDF-")
    assert (
        "Kanat".encode()
        in client.post(route + "/export", json={"format": "csv", "parameters": params}).content
    )
    assert client.delete("/api/sessions/" + sid).status_code == 204
    assert client.get(m["texture_url"]).status_code == 404


def test_projective_card():
    from types import SimpleNamespace

    landmarks = np.zeros((478, 3))
    landmarks[468, :2] = [0.3, 0.5]
    landmarks[473, :2] = [0.62, 0.5]
    obs = SimpleNamespace(landmarks=landmarks, rgb=np.zeros((1000, 1000, 3), np.uint8), yaw=0, pitch=0)
    card = {
        "corners": [[0.1, 0.1], [0.5, 0.1], [0.5, 0.35], [0.1, 0.35]],
        "width_mm": 80,
        "height_mm": 50,
    }
    ipd, meta = card_ipd(obs, card)
    assert ipd == pytest.approx(64, abs=0.001) and meta["method"] == "planar_card"


def test_optional_profile_api_build_and_export(client):
    from benchmarks.profile_api import run_case

    if not Path("runtime/london_profiles/001/right90.jpg").is_file():
        pytest.skip("Yerel tam profil fixture indirilmedi.")
    report = run_case(client, "001")
    assert report["dense_edit_on_sparse_http_status"] == 422
    assert report["edited_glb_bytes"] > 0 and report["texture_size"] == [1024, 1024]
    assert all(
        p["dense_landmarks"] == 0
        and p["geometry_constraint_accepted"]
        and p["texture_contribution_fraction"] > 0
        for p in report["profiles"]
    )
    assert report["max_profile_displacement_mm"] > 0
