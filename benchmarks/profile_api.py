"""Real five-photo upload, build and textured GLB export for three local research participants."""

import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from unittest.mock import patch

import trimesh
from fastapi.testclient import TestClient

from backend import storage
from backend.app import app

ROOT = Path(__file__).resolve().parents[1]


def checked(response):
    response.raise_for_status()
    return response.json()


def run_case(client, subject):
    sid = checked(client.post("/api/sessions", json={"name": "Profil deneyi"}))["id"]
    captured = []
    started = monotonic()
    try:
        for slot in ("front", "right45", "left45", "right90", "left90"):
            folder = "london_profiles" if "90" in slot else "london"
            file = ROOT / "runtime" / folder / subject / (slot + ".jpg")
            with file.open("rb") as stream:
                result = checked(
                    client.post(
                        "/api/validate",
                        data={"session_id": sid, "slot": slot},
                        files={"file": (file.name, stream, "image/jpeg")},
                    )
                )
            if not result["valid"]:
                raise AssertionError((subject, slot, result["issues"]))
            if "90" in slot:
                p = result["metrics"]["profile"]
                captured.append(
                    {
                        "slot": slot,
                        "detector_score": p["score"],
                        "dense_landmarks": result["landmarkCount"],
                        "source_outline_rows": len(p["outline"]),
                    }
                )
        jid = checked(
            client.post(
                "/api/reconstruct", json={"session_id": sid, "engine": "fast", "texture_size": 1024}
            )
        )["id"]
        deadline = monotonic() + 60
        while monotonic() < deadline:
            job = checked(client.get("/api/jobs/" + jid))
            if job["status"] in ("complete", "failed", "cancelled"):
                break
            sleep(0.05)
        if job["status"] != "complete":
            raise AssertionError(job)
        route = "/api/models/" + job["model_id"]
        output = checked(client.get(route))["meta"]
        response = client.post(
            route + "/export", json={"format": "glb", "parameters": {"projection": 1}}
        )
        response.raise_for_status()
        export_seconds = monotonic() - started
        model = trimesh.load(io.BytesIO(response.content), file_type="glb", force="mesh", process=False)
        if model.visual.material.baseColorTexture.size != (1024, 1024):
            raise AssertionError("Eksik GLB dokusu.")
        included = {r["slot"]: r for r in output["profile_fit"]["accepted"]}
        cams = {c["slot"]: c for c in output["cameras"]}
        for item in captured:
            slot = item["slot"]
            item["geometry_constraint_accepted"] = slot in included
            item["camera_metrics"] = included.get(slot)
            item["texture_contribution_fraction"] = cams.get(slot, {}).get(
                "texture_contribution_fraction", 0
            )
        result = client.post(
            route + "/landmarks",
            json={"photo_points": [{"slot": "right90", "vertex": 4, "x": 0.5, "y": 0.5}]},
        )
        return {
            "subject": subject,
            "profiles": captured,
            "excluded": output["profile_fit"]["excluded"],
            "max_profile_displacement_mm": output["profile_fit"]["max_profile_displacement_mm"],
            "edited_glb_bytes": len(response.content),
            "texture_size": list(model.visual.material.baseColorTexture.size),
            "dense_edit_on_sparse_http_status": result.status_code,
            "http_upload_to_export_s": round(export_seconds, 3),
        }
    finally:
        client.delete("/api/sessions/" + sid).raise_for_status()


def main():
    with (
        TemporaryDirectory() as temp,
        patch.object(storage, "ROOT", Path(temp)),
        TestClient(app) as client,
    ):
        result = {
            "dataset": "Face Research Lab London Set v5",
            "protocol": "All five photos served as reconstruction inputs. These are functional input-fit measurements, not withheld accuracy or clinical measurements.",
            "cases": [run_case(client, subject) for subject in ("001", "083", "173")],
        }
    target = ROOT / "benchmarks/london_profile_api.json"
    target.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(target)


if __name__ == "__main__":
    main()
