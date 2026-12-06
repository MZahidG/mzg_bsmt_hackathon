"""Evaluate fitted cranial outlines using the same cameras and facial surface as the coarse head."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from geometry.surface import complete_cranium, template
from preprocessing import analyze
from reconstruction.fast import Camera, make_camera
from reconstruction.fast.profile import _camera
from texture.hair import scalp_basis
from texture.scalp import crown_profile, segment_heads


def meridian_turn(rings):
    """Angular step along equally sampled forehead-to-occiput meridians."""
    seg = np.diff(rings, axis=0)
    seg /= np.maximum(np.linalg.norm(seg, axis=2, keepdims=True), 1e-9)
    return np.rad2deg(np.arccos(np.clip((seg[:-1] * seg[1:]).sum(axis=2), -1, 1)))


def measure(camera, obs, shapes):
    mask = segment_heads([obs])[0]
    if mask is None:
        raise ValueError("Baş maskesi seçilemedi.")
    height, width = obs.rgb.shape[:2]
    scaled_size = np.ceil(np.array([width, height]) * mask["ratio"]).astype(int)
    reference = np.zeros(scaled_size[::-1], np.uint8)
    x, y = np.rint(mask["offset"] * mask["ratio"]).astype(int)
    labels = mask["labels"]
    target_roi = reference[y : y + labels.shape[0], x : x + labels.shape[1]]
    target_roi[:] = labels[: target_roi.shape[0], : target_roi.shape[1]]
    eye = (
        obs.landmarks[[33, 263], 1].mean()
        if len(obs.landmarks) >= 468
        else obs.metrics["profile"]["eye"][1]
    ) * obs.rgb.shape[0]
    eye = int(np.clip(round(eye * mask["ratio"]), 1, len(reference)))
    target = reference[:eye] > 0
    scores = []
    for v, f in shapes:
        xy, _ = camera.project(v)
        pix = np.rint(xy * mask["ratio"]).astype(np.int32)
        visible = np.zeros(reference.shape, np.uint8)
        for tri in pix[f]:
            cv2.fillConvexPoly(visible, tri, 1)
        rendered = visible[:eye] > 0
        scores.append(round(float((rendered & target).sum() / max(1, (rendered | target).sum())), 4))
    return {"slot": obs.slot, "coarse_iou": scores[0], "revised_iou": scores[1]}


def compare(directory, photographs, profile_dir=None):
    m = json.loads((directory / "manifest.json").read_text())
    count = m["geometry_counts"]["face_vertices"]
    with np.load(directory / "model.npz") as data:
        vert, facets, tex = [data[k] for k in ("vertices", "faces", "uv")]
        seam_len = len(data["seam_face"])
    face, facial_faces, uv = vert[:count], facets[facets[:, 0] < count], tex[:count]
    old, old_faces, _, _, seam = complete_cranium(face, facial_faces, uv, np.ones((count,)))
    head = m["scalp"]
    old[:, 1] += head["crown_adjust_mm"] * crown_profile(old, count, len(seam))
    old += np.einsum(
        "nmc,m->nc", scalp_basis(old, count, len(seam)), head["volume_coefficients_model_mm"]
    )
    cap = vert[count:-1].reshape(-1, seam_len, 3)
    cap = np.concatenate([cap, np.broadcast_to(vert[-1], (1, seam_len, 3))])
    # Identical fitted positions at every other ring isolate interpolation from outline fitting.
    curvature = [float(np.percentile(meridian_turn(surface), 90)) for surface in (cap[::2], cap)]
    cam_records = {c["slot"]: c for c in m["cameras"]}
    comparison = []
    for slot in ("front", "right45", "left45", "right90", "left90"):
        ob = analyze(
            (profile_dir if slot.endswith("90") and profile_dir else photographs) / (slot + ".jpg"), slot
        )
        try:
            if slot in cam_records:
                c = cam_records[slot]
                cam = Camera(
                    np.asarray(c["rotation"]),
                    np.asarray(c["translation_mm"]),
                    c["focal_px"],
                    np.asarray(c["center_px"]),
                )
            elif len(ob.landmarks) >= 468:
                cam = make_camera(face[:468], ob)
            elif ob.metrics.get("profile"):
                cam = _camera(face[:468], template()[1], ob)[0]
            else:
                raise ValueError("Profil kamerası bağımsız kaydedilemedi.")
            comparison.append(measure(cam, ob, [(old, old_faces), (vert, facets)]))
        except (ValueError, np.linalg.LinAlgError) as exc:
            comparison.append({"slot": slot, "unscored": str(exc)})
    return {
        "views": comparison,
        "meridian_turn_p90_deg": {"before": round(curvature[0], 3), "after": round(curvature[1], 3)},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("photos", type=Path)
    parser.add_argument("--profiles", type=Path)
    opts = parser.parse_args()
    print(json.dumps(compare(opts.model, opts.photos, opts.profiles), indent=2))
