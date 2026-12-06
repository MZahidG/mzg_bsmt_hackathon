"""Audit movement bounds and unilateral widths on existing research heads.

Supply each labelled model directory with --case SUBJECT DIRECTORY.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np

from anatomy import LANDMARKS, frame
from benchmarks.deformation_sweep import evaluate
from deformation import DEFORMATION_VERSION, TOOLS, deform, detail_driver, fields, safe_fraction


def audit(case):
    label, directory = case
    model = Path(directory)
    report = evaluate(model)
    report["subject"] = label
    with np.load(model / "model.npz", allow_pickle=False) as mesh:
        vertices, faces = mesh["vertices"], mesh["faces"]
        manifest = model / "manifest.json"
        nostrils = json.loads(manifest.read_text()).get("nostrils") if manifest.exists() else None
        tools = fields(vertices, faces, LANDMARKS, driver=detail_driver(mesh), uv=mesh["uv"], nostrils=nostrils)
    lateral_axis = frame(vertices)[0]
    names = {spec[0]: spec[6] for spec in TOOLS}
    extrema, unilateral = {}, {}
    for tool in tools:
        key = tool["id"]
        extrema[key] = []
        max_error = max_opposite_motion = 0.0
        min_fraction = 1.0
        for limit in ("min", "max"):
            amount = tool[limit]
            target = deform(vertices, [tool], {key: amount})
            extrema[key].append(round(float(safe_fraction(vertices, target, faces)), 7))
            if not tool["bilateral"]:
                continue
            right, left = [LANDMARKS[name] for name in names[key]]
            for side, anchor, other, direction in (("left", left, right, 1), ("right", right, left, -1)):
                target = deform(vertices, [tool], {key: amount}, {key: side})
                fraction = safe_fraction(vertices, target, faces)
                movement = fraction * (target - vertices)
                max_error = max(max_error, abs(movement[anchor] @ lateral_axis - direction * amount))
                max_opposite_motion = max(max_opposite_motion, np.linalg.norm(movement[other]))
                min_fraction = min(min_fraction, fraction)
        if tool["bilateral"]:
            unilateral[key] = {
                "max_applied_handle_error_mm": round(float(max_error), 7),
                "max_opposite_handle_motion_mm": round(float(max_opposite_motion), 7),
                "minimum_guard_fraction": round(float(min_fraction), 7),
            }
    report["single_tool_guard_fractions_min_max"] = extrema
    report["unilateral_width_extremes"] = unilateral
    print(
        label,
        "failures",
        report["failures"],
        "limited",
        report["cases_limited_by_geometry_guard"],
        flush=True,
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case", nargs=2, action="append", required=True, metavar=("SUBJECT", "DIRECTORY")
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    source_hashes = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted((root / "deformation").glob("*.py"))
    }
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        reports = list(executor.map(audit, args.case))
    output = {
        "protocol": (
            "On each immutable reconstructed head, test each of the 12 sliders at both endpoints, all "
            "minima, all maxima and 24 mixed extremes (seed 20261205). Count inverted triangles and "
            "intersections in the moving region after applying the same orientation guard as the studio. "
            "Also test the four widths at both endpoints on both individual sides; measure requested "
            "lateral excursion at the selected anchor and residual displacement of its contralateral mate. "
            "This is a geometry stress test. It does not measure postoperative or perceptual accuracy."
        ),
        "deformation_version": DEFORMATION_VERSION,
        "deformation_source_sha256": source_hashes,
        "results": reports,
    }
    args.output.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n")
