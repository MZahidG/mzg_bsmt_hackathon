"""Exercise optional sparse profiles as inputs; this is separate from the held-out angle benchmark."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np

from preprocessing import analyze
from reconstruction import run
from geometry.quality import inspect

ROOT = Path(__file__).resolve().parents[1]


def benchmark(subject, engine="fast"):
    t = perf_counter()
    folder = ROOT / "runtime/london" / subject
    poses = [analyze(folder / (s + ".jpg"), s) for s in ("front", "right45", "left45")]
    profiles = [
        analyze(ROOT / "runtime/london_profiles" / subject / (s + ".jpg"), s)
        for s in ("right90", "left90")
    ]
    out = ROOT / "runtime/profile_application" / subject
    result = run(poses + profiles, out, engine)
    elapsed = perf_counter() - t
    mesh = np.load(out / "model.npz")
    quality = inspect(mesh["vertices"], mesh["faces"], mesh["uv"])
    cameras = {c["slot"]: c for c in result["cameras"]}
    info = result["profile_fit"]
    for item in info["accepted"]:
        item["face_atlas_share"] = cameras[item["slot"]]["texture_contribution_fraction"]
    (out / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    return {
        "subject": subject,
        "engine": result["engine"],
        "landmark_counts": [len(ob.landmarks) for ob in profiles],
        "input_to_texture_s": elapsed,
        "sparse_profile": info,
        "quality": quality,
    }


if __name__ == "__main__":
    rows = [benchmark(s) for s in ("001", "083", "173")]
    report = {
        "protocol": "Five-photo integration, not held out: three dense facial landmark photos plus two measured "
        "sparse full profiles. Eye/mouth and non-nasal silhouette fit the profile pose. Forty eligible "
        "nasal silhouette rows per side adjust depth locally. Residuals are in-sample, in pixels. "
        "Weights are fractional observed face atlas contributions. Three-photo-only quality benchmark "
        "is recorded separately in london_heldout_profiles.json.",
        "rows": rows,
    }
    (ROOT / "benchmarks/profile_input_metrics.json").write_text(json.dumps(report, indent=2) + "\n")
