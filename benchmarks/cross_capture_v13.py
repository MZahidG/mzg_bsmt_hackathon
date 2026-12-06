"""Evaluate a frozen three-photo reconstruction on two preselected HSRD subjects.

Use --fetch to download the hash-pinned, consented inputs into a private runtime folder.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from benchmarks.dense_reference import point_distances, stats
from benchmarks.scan_reference import ANCHORS, NOSE, read_scan, reference_surface, similarity
from geometry.quality import inspect
from geometry.surface import subdivide, template
from preprocessing import analyze, validate_set
from reconstruction import run
from scripts.fetch_benchmark_data import download

COHORTS = {
    "initial": ("HSR0015-Body-009", "HSR0023-Body-017"),
    "reserve": ("HSR0027-Body-004", "HSR0028-Body-010"),
    "diagnostic": ("HSR0015-Body-009",),
}
CAPTURES = {
    "front": ("A05",),
    "right45": ("F06",),
    "left45": ("B04", "B05", "B06", "AB04", "AB05", "B03"),
}


def evaluate(folder):
    attempts, captures, selected = [], [], {}
    for slot, cameras in CAPTURES.items():
        for camera in cameras:
            path = folder / (camera + ".jpg")
            if not path.is_file():
                continue
            ob = analyze(path, slot)
            attempts.append(dict(slot=slot, camera=camera, ok=bool(ob.ok), errors=ob.errors))
            if ob.ok:
                selected[slot] = camera
                captures.append(ob)
                break

    row = {"pose": folder.name, "attempts": attempts, "selected_photos": selected}
    issues = validate_set(captures)
    if issues:
        return {**row, "status": "capture_rejected", "reason": issues}
    work = folder / "reconstruction"
    try:
        model = run(captures, work, engine="auto", texture_size=2048, skin_cleanup=True)
    except (ValueError, RuntimeError) as error:
        return {**row, "status": "reconstruction_failed", "reason": str(error)}
    row.update(
        engine=model["engine"],
        engine_version=model["engine_version"],
        geometry_counts=model["geometry_counts"],
    )
    with np.load(work / "model.npz", allow_pickle=False) as mesh:
        v, f, uv = [mesh[k] for k in ("vertices", "faces", "uv")]
    row["mesh_quality"] = inspect(v, f, uv, self_intersections=True)

    # Only after the production model is written, open the independent reference.
    canonical, triangles, uv = template()
    nasal = np.isin(np.arange(468), NOSE).astype(float)
    if model["engine"] != "fast":
        for _ in range(2):
            canonical, triangles, uv, pairs = subdivide(canonical, triangles, uv)
            nasal = np.r_[nasal, nasal[pairs].mean(1)]
    nasal = nasal >= 0.5
    try:
        reference = reference_surface(*read_scan(folder / "LOD1.obj"))
    except ValueError as error:
        return {**row, "status": "reference_registration_failed", "reason": str(error)}
    anchors = reference["anchors"]
    for name, points in (("photo_model", v[: len(canonical)]), ("unmodified_template", canonical)):
        aligned, scale = similarity(points, anchors)
        errors = point_distances(aligned, reference["triangles"])
        row[name] = {
            **stats(errors, nasal),
            "scale_after_similarity": round(scale, 5),
            "anchor_rms_mm": round(
                float(np.mean(np.sum((aligned[ANCHORS] - anchors) ** 2, axis=1)) ** 0.5), 4
            ),
        }
    return {**row, "status": "scored"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cohort", choices=COHORTS, default="initial")
    parser.add_argument("--fetch", action="store_true", help="Fetch the licensed public inputs")
    args = parser.parse_args()
    cohort = args.cohort
    suffix = "_reserve" if cohort == "reserve" else ""
    index = Path(__file__).with_name(f"cross_capture_v13{suffix}_fixtures.json")
    for archive in json.loads(index.read_text()):
        for file in archive["files"]:
            if file["destination"].split("/")[0] not in COHORTS[cohort]:
                continue
            if args.fetch:
                download(archive, file, args.captures)
            elif not (args.captures / file["destination"]).is_file():
                parser.error(f"Missing {file['destination']}. Use --fetch to retrieve the inputs.")
    detector = Path(__file__).resolve().parents[1] / "preprocessing/vision.py"
    sources = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (detector, detector.with_name("localization.py"))
        if path.exists()
    }
    rows = [evaluate(args.captures / pose) for pose in COHORTS[cohort]]
    selection = {
        "initial": "Two lexicographically first unseen person IDs and lowest-indexed published pose of each.",
        "reserve": (
            "Next two unseen person IDs by the same pinned catalogue order and lowest-indexed "
            "published pose each, selected after the initial cohort but before inspecting "
            "either new identity. No participants replaced."
        ),
        "diagnostic": (
            "Repeat the originally rejected HSR0015 capture after changing face localization. "
            "The original failure informed debugging. This diagnostic is excluded from both independent scores."
        ),
    }[cohort]
    if cohort != "diagnostic":
        selection += (
            " These subjects were not used in development or threshold tuning. The HSRD capture "
            "rig has been used previously on a different person."
        )
    protocol = {
        "source": "https://huggingface.co/datasets/digitalrealitylab/HSRD-100",
        "revision": "fe753f2eb34ec0194511eecebbcbffa2fddb67e1",
        "license": "CC BY 4.0, Digital Reality Lab, consenting participants, research and development use",
        "cohort": cohort,
        "detector_sources_sha256": sources,
        "selection": selection,
        "captures": (
            "Same three camera designations used on HSR0040. If the left photo is rejected, try "
            "adjacent left camera designations in fixed order, taking the first passing the "
            "ordinary validator. Errors and replacement recorded. No registration, subject "
            "parameters or capture settings tuned to scan scores."
        ),
        "distance": (
            "LOD1 scan opened after reconstruction. Fit rotation, translation and isotropic scale "
            "to 18 non-nasal landmarks on the coloured scan projection. Report nearest scan-triangle "
            "distance from regular facial surface samples across 468 points (fast) or 7,257 (dense); "
            "dense nasal subset uses original 28 nasal landmark labels propagated over two "
            "subdivisions with cutoff 0.5. Excludes auxiliary alar/cranium vertices. Millimetres "
            "are in the aligned reference scan coordinates; includes scan processing, correspondence "
            "and registration error. No direct physical scale or clinical accuracy test."
        ),
        "counts": {
            "attempted_people": len(rows),
            "reconstructed_people": sum("mesh_quality" in r for r in rows),
            "scored_people": sum(r["status"] == "scored" for r in rows),
        },
        "results": rows,
    }
    args.output.write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n")
    for row in rows:
        print(row["pose"], row["status"], row.get("photo_model"), row.get("reason"), flush=True)


if __name__ == "__main__":
    main()
