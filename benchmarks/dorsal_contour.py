"""Measure how a fitted rest mesh reproduces the photographed dorsal folds."""

import argparse
import json
from pathlib import Path

import numpy as np

from backend.appearance import _pose
from backend.storage import load_obs
from geometry.dorsal_capture import fit_oblique_dorsum


def measure(directory):
    d = Path(directory)
    manifest = json.loads((d / "manifest.json").read_text())
    shots = [
        (load_obs(d / "sources" / cam["slot"]), _pose(cam))
        for cam in manifest["cameras"]
        if cam.get("source") == "photo" and cam["slot"] != "back"
    ]
    with np.load(d / "model.npz") as mesh:
        facial_count = manifest["geometry_counts"]["face_vertices"]
        v = mesh["vertices"][:facial_count]
        f = mesh["faces"]
        _, report = fit_oblique_dorsum(v, f[f.max(1) < facial_count], shots)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", nargs=2, metavar=("NAME", "DIRECTORY"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = {
        "measurement": "Mean and median absolute projected dorsal-fold discrepancy in measured camera pixels. The same input-photo traces and image scanlines are used before and after. This is an in-sample image-fit metric.",
        "subjects": {name: measure(directory) for name, directory in args.case},
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
