"""Evaluate saved three-photo models on full-profile photographs excluded from fitting."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from benchmarks.heldout_profile import evaluate, shared_rows, source_outline
from geometry.quality import inspect
from geometry.surface import template


def benchmark(root, data, subjects):
    rows = []
    canonical, canonical_faces, _ = template()
    for subject in subjects:
        sid, mid = (root / f"latest-{subject}.txt").read_text().strip().split("-")
        model = root / sid / "models" / mid
        meta = json.loads((model / "manifest.json").read_text())
        assert {c["slot"] for c in meta["cameras"]} == {"left45", "right45", "front"}
        with np.load(model / "model.npz") as mesh:
            v, f, uv = [mesh[k] for k in ("vertices", "faces", "uv")]
        checks = inspect(v, f, uv)
        face_count = meta["geometry_counts"]["face_vertices"]
        faces = f[f.max(axis=1) < face_count]
        result = {"subject": subject, "mesh": checks, "profiles": []}
        for slot, sign in [("left90", -1), ("right90", 1)]:
            with Image.open(data / subject / (slot + ".jpg")) as image:
                reference = SimpleNamespace(rgb=np.array(image.convert("RGB")))
            row = {"slot": slot}
            try:
                outline = source_outline(reference.rgb, sign)
                fitted, curve = evaluate(v[:face_count], faces, reference, sign, outline)
                prior, prior_curve = evaluate(canonical, canonical_faces, reference, sign, outline)
                row["surface"] = fitted
                if fitted["scoreable"] and prior["scoreable"]:
                    row["same_source_rows"] = shared_rows(outline[0], curve, prior_curve)
            except ValueError as exc:
                row["unscored"] = str(exc)
            result["profiles"].append(row)
        rows.append(result)
    return {
        "selection": "From the five London neutral archives, intersect available subject IDs, exclude development IDs 001, 083, 173, sort by SHA-256 of 'rhinova-1.3-heldout|'+ID and take the first five before image inspection. No changes were fitted to these participants.",
        "protocol": "Three required photos, auto and 2048 atlas. Both full-profile images excluded from reconstruction. Orthographic profile registered by scale/roll/translation using non-nasal forehead, lip and chin rows. Compare horizontal nasal contour in common source rows with a separately registered canonical control. These are photo pixels, not 3D distances. Mesh topology checked after welding duplicated UV boundaries.",
        "rows": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("subjects", nargs="+")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(benchmark(args.workspace, args.data, args.subjects), indent=2) + "\n"
    )
