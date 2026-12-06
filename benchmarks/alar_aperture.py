"""Measure whether the flare slider widens both reconstructed nostril openings."""

import argparse
import json
from pathlib import Path

import numpy as np

from anatomy import LANDMARKS, unit
from deformation import deform, detail_driver, fields, safe_fraction
from geometry.nostrils import ring_samples


def measure(model):
    manifest = json.loads((model / "manifest.json").read_text())
    with np.load(model / "model.npz", allow_pickle=False) as mesh:
        v, f, uv = mesh["vertices"], mesh["faces"], mesh["uv"]
        all_tools = fields(v, f, LANDMARKS, driver=detail_driver(mesh), uv=uv, nostrils=manifest["nostrils"])
    tool = next(t for t in all_tools if t["id"] == "flare")
    surfaces = {}
    for amount in (tool["min"], 0, tool["max"]):
        target = deform(v, [tool], {"flare": amount})
        surfaces[amount] = v + safe_fraction(v, target, f) * (target - v)
    face_triangles = f[f.max(axis=1) < manifest["geometry_counts"]["face_vertices"]]
    result = {}
    for side, opening in manifest["nostrils"].items():
        indices, bary = ring_samples(uv, face_triangles, opening)
        normal = unit(np.array(opening["modeling_axis"]))
        areas = {}
        for amount, surface in surfaces.items():
            rim = np.einsum("ki,kij->kj", bary, surface[indices])
            rim -= rim.mean(0)
            area_vector = np.cross(rim, np.roll(rim, -1, axis=0)).sum(0) / 2
            areas[amount] = abs(area_vector @ normal)
        result[side] = {
            "aperture_area_in_rest_plane_model_mm2": {
                key: round(float(a), 5) for key, a in areas.items()
            },
            "change_percent": {
                key: round(float(100 * (a / areas[0] - 1)), 3) for key, a in areas.items()
            },
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case", action="append", nargs=2, metavar=("SUBJECT", "MODEL_DIR"), required=True
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {
        "method": (
            "Sample 72 equally spaced angles on each subject's UV footprint ellipse, map every sample "
            "by barycentric interpolation on the reconstructed facial mesh, and use polygon vector "
            "area projected onto the fixed original vestibule plane. Reuse the same triangle indices, "
            "UV weights and plane at -2, 0 and +2 mm bilateral flare. Measures the modeled visible "
            "opening, not the person's physiological cross-sectional area or air flow."
        ),
        "research_participants": {name: measure(Path(directory)) for name, directory in args.case},
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
