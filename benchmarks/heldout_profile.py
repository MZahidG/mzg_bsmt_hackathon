"""Held-out full-profile silhouette test. Neither the photos nor their outlines enter a reconstruction."""

import json
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from scipy.optimize import least_squares
from scipy.ndimage import median_filter

from benchmarks.reconstruction import benchmark
from preprocessing import analyze
from geometry.surface import template
from texture.scalp import segmenter

ROOT = Path(__file__).resolve().parents[1]


def source_outline(rgb, sign):
    """Locate the person-side background edge, seeded by a semantic head mask."""
    h, w = rgb.shape[:2]
    scale = min(1.0, 640 / max(w, h))
    small = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    result = segmenter().segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=small))
    labels = result.category_mask.numpy_view().copy()
    skin = (labels == 3).astype("uint8")
    count, cc, stats, _ = cv2.connectedComponentsWithStats(skin)
    if count <= 1:
        raise ValueError("Profilde yüz derisi maskesi bulunamadı.")
    face = cc == np.argmax(stats[1:, cv2.CC_STAT_AREA]) + 1
    yface, xface = np.nonzero(face)
    mask = (face | (labels == 1)).astype("uint8")
    _, cc = cv2.connectedComponents(mask)
    mask = cc == cc[yface[len(yface) // 2], xface[len(xface) // 2]]
    mask = cv2.resize(mask.astype("uint8"), (w, h), interpolation=cv2.INTER_NEAREST)
    face_h = (yface.max() - yface.min()) / scale
    skin_range = [float(yface.min() / scale), float(yface.max() / scale)]
    if sign < 0:
        mask = mask[:, ::-1]
        rgb = rgb[:, ::-1]
    # Evaluate edge against actual source RGB rather than calling low-resolution
    # segmentation mask boundaries pixel-accurate. Work in increasing outward X.
    rgb = cv2.GaussianBlur(rgb, (3, 3), 0.65).astype(np.float32)
    out = np.full(h, np.nan)
    reach = max(14, int(face_h * 0.06))
    for y in range(
        max(0, int(skin_range[0] - face_h * 0.10)), min(h, int(skin_range[1] + face_h * 0.12))
    ):
        cols = np.flatnonzero(mask[y])
        if len(cols) < 10:
            continue
        sem = cols[-1]
        start, stop = max(0, sem - reach), min(w, sem + reach + 1)
        background = rgb[y, min(w, stop) : min(w, stop + reach)]
        if len(background) < 8:
            continue
        bg = np.median(background, axis=0)
        noise = np.median(np.linalg.norm(background - bg, axis=1))
        if noise > 18:
            continue
        inside = np.linalg.norm(rgb[y, start:stop] - bg, axis=1) > max(14.0, 5 * noise)
        persistent = np.convolve(inside.astype(float), np.ones(4), mode="valid")
        visible = np.flatnonzero(persistent >= 3.99)
        if len(visible) and visible[-1] + 3 < stop - start - 1:
            out[y] = start + visible[-1] + 3
    if np.isfinite(out).sum() < face_h * 0.32:
        raise ValueError("Fotoğraf arka planından yeterli profil sınırı ayrılamadı.")
    # X is reflected only for calculation; output row coordinates remain original.
    return out, skin_range, face_h


def exterior(vertices, faces, samples=256):
    """Frontmost z along a set of anatomical y rows using line/triangle intersections."""
    y = np.linspace(vertices[152, 1] + 0.5, vertices[10, 1] - 0.5, samples)
    rows = np.full(samples, -np.inf)
    edges = np.unique(np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0)
    for a, b in vertices[edges]:
        if abs(b[1] - a[1]) < 0.00001:
            continue
        t = (y - a[1]) / (b[1] - a[1])
        hit = (t >= 0) & (t <= 1)
        rows[hit] = np.maximum(rows[hit], a[2] + t[hit] * (b[2] - a[2]))
    return y, rows


def evaluate(vertices, faces, obs, sign, outline, out_file=None):
    out, skin_y, height = outline
    y, z = exterior(vertices, faces)
    ok = np.isfinite(z)
    y, z = y[ok], z[ok]
    # Anatomical exclusion is fixed independently of the new photograph.
    nose = (y >= vertices[2, 1] + 1) & (y <= vertices[168, 1] - 1)
    anchors = (y > vertices[168, 1] + 9) | (y < vertices[2, 1] - 10)
    nz = np.isfinite(out)
    source_y = np.flatnonzero(nz)
    source_x = median_filter(out[nz], 5, mode="nearest")
    # Normalize by the visible skin bounding box, then allow only one 2D
    # similarity (zoom, roll and translation) for this unknown profile camera.
    s0 = height / np.ptp(y)
    yc = (np.max(y) + np.min(y)) / 2.0
    zc = np.median(z[anchors])
    observed_center = np.mean(skin_y)
    initial_tx = np.median(source_x)

    def project(p):
        s, theta, dx, dy = p
        x, yy = (z - zc) * s * s0, -(y - yc) * s * s0
        angle = np.deg2rad(theta)
        return (
            x * np.cos(angle) - yy * np.sin(angle) + initial_tx + dx * height,
            yy * np.cos(angle) + x * np.sin(angle) + observed_center + dy * height,
        )

    def residual(p):
        x, yy = project(p)
        interp = np.interp(yy[anchors], source_y, source_x)
        outside = yy[anchors] - np.clip(yy[anchors], source_y[0], source_y[-1])
        return np.r_[x[anchors] - interp, outside]

    res = least_squares(
        residual,
        [1.0, 0.0, 0.0, 0.0],
        bounds=([0.72, -10, -0.25, -0.15], [1.35, 10, 0.25, 0.15]),
        loss="soft_l1",
        f_scale=4.0,
    )
    x, yy = project(res.x)
    # Score only rows with real nearby background transitions. Long mask gaps
    # may be interpolated for display but must not contribute to the metric.
    nearest = np.searchsorted(source_y, yy).clip(0, len(source_y) - 1)
    near_dist = np.minimum(abs(yy - source_y[nearest]), abs(yy - source_y[(nearest - 1).clip(0)]))
    valid = near_dist <= 2
    expected = np.interp(yy, source_y, source_x)
    delta = x - expected
    n = nose & valid
    a = anchors & valid
    anchor_err = float(np.median(abs(delta[a]))) if a.any() else None
    aligned = a.sum() >= 24 and n.sum() >= 12 and anchor_err < 0.06 * height
    if out_file is not None:
        img = obs.rgb.copy()
        w = img.shape[1]
        unflip = (lambda val: w - 1 - val) if sign < 0 else (lambda val: val)
        for sy, sx in zip(source_y, source_x):
            cv2.circle(img, (round(unflip(sx)), round(sy)), 1, (255, 192, 35), -1)
        for k in range(len(x)):
            if not (n[k] or a[k]):
                continue
            cv2.circle(
                img,
                (round(unflip(x[k])), round(yy[k])),
                2,
                (24, 233, 199) if n[k] else (180, 116, 230),
                -1,
            )
        cv2.imwrite(str(out_file), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    ret = {
        "pose_fit": "fixed orthographic profile + four-parameter 2D similarity",
        "signed_orientation": sign,
        "non_nasal_anchor_samples": int(a.sum()),
        "nasal_samples": int(n.sum()),
        "segmented_face_height_px": round(height, 1),
        "alignment_median_abs_x_px": round(anchor_err, 2) if a.any() else None,
        "scale_px_per_model_mm": round(s0 * res.x[0], 3),
        "roll_deg": round(float(res.x[1]), 2),
        "scoreable": bool(aligned),
    }
    if aligned:
        ret.update(
            nasal_median_abs_x_px=round(float(np.median(abs(delta[n]))), 2),
            nasal_p95_abs_x_px=round(float(np.quantile(abs(delta[n]), 0.95)), 2),
            nasal_mean_signed_x_px=round(float(np.mean(delta[n])), 2),
            nasal_median_percent_of_segmented_face_height=round(
                100 * float(np.median(abs(delta[n]))) / height, 2
            ),
        )
    order = np.argsort(yy[n])
    return ret, (yy[n][order], x[n][order])


def shared_rows(outline, fitted_curve, template_curve):
    # Both surfaces are evaluated against the *same* source RGB scanlines even
    # when their own physical landmarks and estimated zoom differ.
    ys1, x1 = fitted_curve
    ys2, x2 = template_curve
    if min(len(ys1), len(ys2)) < 2:
        return None
    lo = int(np.ceil(max(ys1[0], ys2[0])))
    hi = int(np.floor(min(ys1[-1], ys2[-1])))
    rows = np.arange(lo, hi + 1)
    rows = rows[(rows >= 0) & (rows < len(outline))]
    rows = rows[np.isfinite(outline[rows])]
    if len(rows) < 12:
        return None
    target = median_filter(outline[np.isfinite(outline)], 5, mode="nearest")
    reference = np.interp(rows, np.flatnonzero(np.isfinite(outline)), target)
    dist1 = abs(np.interp(rows, ys1, x1) - reference)
    dist2 = abs(np.interp(rows, ys2, x2) - reference)
    return {
        "source_scanlines": len(rows),
        "y_start": int(rows[0]),
        "y_end": int(rows[-1]),
        "fitted_median_abs_x_px": round(float(np.median(dist1)), 2),
        "template_median_abs_x_px": round(float(np.median(dist2)), 2),
    }


def main():
    case_dir = ROOT / "runtime/first/verification"
    rows = []
    for subject in ("001", "083", "173"):
        benchmark(ROOT / "runtime/london" / subject, case_dir / subject)
        model = np.load(case_dir / subject / "model.npz")
        v, f = model["vertices"][:468], model["faces"]
        f = f[f.max(1) < len(v)]
        for slot, sign in [("left90", -1), ("right90", 1)]:
            source = ROOT / "runtime/london_profiles" / subject / (slot + ".jpg")
            ob = analyze(source, slot, profile_fallback=False)
            row = {
                "subject": subject,
                "slot": slot,
                "validation_accepted": ob.ok,
                "landmarks_detected": len(ob.landmarks),
                "dense_landmarker_detected": len(ob.landmarks) >= 468,
                "validation_method": ("yunet-silhouette" if "profile" in ob.metrics else "mediapipe"),
                "validation_errors": ob.errors,
            }
            try:
                outline = source_outline(ob.rgb, sign)
                row["fitted_surface"], fitted_curve = evaluate(
                    v, f, ob, sign, outline, case_dir / subject / ("heldout_" + slot + ".jpg")
                )
                canonical, cf, _ = template()
                row["template_control"], control_curve = evaluate(canonical, cf, ob, sign, outline)
                if row["fitted_surface"]["scoreable"] and row["template_control"]["scoreable"]:
                    row["same_source_rows"] = shared_rows(outline[0], fitted_curve, control_curve)
            except ValueError as exc:
                row["reason"] = str(exc)
            rows.append(row)
    report = {
        "dataset": "Face Research Lab London Set v5, neutral_left_profile and neutral_right_profile",
        "reconstruction_inputs": ["front", "right45", "left45"],
        "evaluation_inputs": ["left90", "right90"],
        "rows": rows,
        "protocol": "Frozen neutral three-view reconstruction. No profile contributed to geometry, UV texture or training. "
        "MediaPipe validation success is reported independently. Profile comparison uses the 2D outer "
        "RGB/background boundary near the independently segmented foreground, fixed nominal ±90° "
        "orthographic view and scale, roll and translation fitted on forehead/lip/chin rows only. "
        "The nasal band is excluded from that fit. Pixel errors are horizontal silhouette disagreements, "
        "not anatomical landmark reprojection or 3D distances. Camera yaw, projection, skin masks, "
        "crop and pose residuals may bias results. Template is aligned by the same rule.",
    }
    (ROOT / "benchmarks/london_heldout_profiles.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    )
    for row in rows:
        print(row["subject"], row["slot"], row.get("fitted_surface", row.get("reason")), flush=True)


if __name__ == "__main__":
    main()
