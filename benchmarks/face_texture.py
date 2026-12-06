"""Compare the measured facial texture in matched source cameras at native photographic sampling."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from backend.storage import load_obs
from benchmarks.source_render import render_source


def camera_metrics(reference, first, second, region):
    """Fidelity at native resolution; high-pass energy alone could also rise with noise."""
    region = cv2.erode(region.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)

    def detail(image):
        luminance = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
        return (luminance - cv2.GaussianBlur(luminance, (0, 0), 1.65))[region]

    ref = detail(reference)
    denom = max(1.0e-6, np.linalg.norm(ref))
    faces = {}
    for key, image in (("before", first), ("after", second)):
        high = detail(image)
        faces[key] = {
            "highpass_rms_relative_to_source": round(float(np.linalg.norm(high) / denom), 4),
            "highpass_cosine_to_source": round(
                float(np.dot(ref, high) / (denom * max(np.linalg.norm(high), 1e-6))), 4
            ),
            "mean_abs_rgb_error": round(
                float(np.abs(image[region].astype(float) - reference[region]).mean()), 3
            ),
        }
    return {"pixels": int(region.sum()), **faces}


def compare(baseline, revised):
    manifest = json.loads((baseline / "manifest.json").read_text())
    with np.load(baseline / "model.npz", allow_pickle=False) as mesh:
        vertices, triangles, uv = [mesh[key] for key in ("vertices", "faces", "uv")]
    # For a texture-only comparison the geometry and projection are held fixed.
    facial = triangles.max(axis=1) < manifest["geometry_counts"]["face_vertices"]
    atlases = []
    for path in (baseline, revised):
        with Image.open(path / "texture.png") as image:
            atlases.append(np.asarray(image.convert("RGB")))
    old, new = atlases
    if old.shape != new.shape:
        raise ValueError("Compare atlases at the same resolution.")
    pair = np.concatenate((old, new), axis=2)
    views = []
    for cam in manifest["cameras"]:
        if cam["source"] != "photo" or cam["observation_type"] != "dense_landmarks":
            continue
        obs = load_obs(baseline / "sources" / cam["slot"])
        rendered, visible = render_source(vertices, triangles[facial], uv, pair, cam)
        first, second = np.split(rendered, 2, axis=-1)
        results = camera_metrics(obs.rgb, first.copy(), second.copy(), visible)
        views.append({"slot": cam["slot"], **results})
    return views


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("revised", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.baseline, args.revised), indent=2))
