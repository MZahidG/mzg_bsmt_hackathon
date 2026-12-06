"""Metric multi-view calibration with a known, rigidly head-mounted planar checkerboard."""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

PATTERN = (7, 5)


@dataclass
class CheckerCalibration:
    intrinsics: list
    indices: list
    board_rotations: list
    board_translations: list
    report: dict

    def head_scale(self, cameras):
        estimates, board_t, head_t = [], [], []
        for i, rb, tb in zip(self.indices, self.board_rotations, self.board_translations):
            cam = cameras[i]
            estimates.append(rb.T @ cam.rotation)
            board_t.append(rb.T @ tb)
            head_t.append(rb.T @ cam.translation)
        rotations = Rotation.from_matrix(np.stack(estimates))
        rig_rotation = rotations.mean()
        rotation_error = np.degrees((rig_rotation.inv() * rotations).magnitude())
        h, b = np.asarray(head_t), np.asarray(board_t)
        hc, bc = h - h.mean(axis=0), b - b.mean(axis=0)
        denom = np.sum(hc**2)
        if denom < 500:
            raise ValueError("Kart pozları arasındaki bakış farkı ölçek için yetersiz.")
        factor = float(np.sum(hc * bc) / denom)
        residuals = factor * h - b
        rms = float(np.sqrt(np.mean(np.sum((residuals - residuals.mean(axis=0)) ** 2, axis=1))))
        if rotation_error.max() > 10 or not 0.55 <= factor <= 1.8 or rms > 8:
            raise ValueError(
                "Kart başa göre hareket etmiş veya pozlar tutarsız. Kartı başa sabitleyerek tekrar çekin."
            )
        return factor, dict(
            self.report,
            factor=factor,
            rig_rms_mm=rms,
            rig_rotation_max_error_deg=float(rotation_error.max()),
        )


def calibrate_corners(corners, dims, indices, square_mm):
    if len(indices) < 3:
        raise ValueError("En az üç farklı fotoğrafta 7 × 5 iç köşeli satranç deseni görünmeli.")
    width, height = dims[indices[0]]
    board = np.zeros((PATTERN[0] * PATTERN[1], 3), np.float32)
    board[:, :2] = np.mgrid[0 : PATTERN[0], 0 : PATTERN[1]].T.reshape(-1, 2) * square_mm
    scaled = []
    for pts, i in zip(corners, indices):
        w, h = dims[i]
        if abs((width / height) / (w / h) - 1) > 0.02:
            raise ValueError("Kalibrasyon fotoğraflarında aynı kamera, kırpma ve en-boy oranı gerekli.")
        scaled.append((pts.reshape(-1, 1, 2) * [width / w, height / h]).astype(np.float32))
    f = 1.25 * max(width, height)
    matrix = np.array([[f, 0.0, width / 2], [0.0, f, height / 2], [0.0, 0.0, 1.0]])
    flags = (
        cv2.CALIB_USE_INTRINSIC_GUESS
        | cv2.CALIB_FIX_ASPECT_RATIO
        | cv2.CALIB_FIX_PRINCIPAL_POINT
        | cv2.CALIB_ZERO_TANGENT_DIST
        | cv2.CALIB_FIX_K1
        | cv2.CALIB_FIX_K2
        | cv2.CALIB_FIX_K3
    )
    rms, k, _, rvecs, tvecs = cv2.calibrateCamera(
        [board] * len(indices), scaled, (width, height), matrix, None, flags=flags
    )
    if (
        not np.isfinite(rms)
        or rms > 2
        or not 0.4 * max(width, height) <= k[0, 0] <= 4 * max(width, height)
    ):
        raise ValueError(
            "Karttan güvenilir kamera odağı kestirilemedi. Farklı açılarda düz ve keskin çekimler gerekli."
        )
    rb = [cv2.Rodrigues(r)[0] for r in rvecs]
    span = max(np.degrees(np.arccos(np.clip(np.dot(a[:, 2], b[:, 2]), -1, 1))) for a in rb for b in rb)
    if span < 25:
        raise ValueError("Kartın farklı pozlarda en az 25° yön farkı göstermesi gerekiyor.")
    intrinsics = [None] * len(dims)
    for i in indices:
        w, h = dims[i]
        intrinsics[i] = (float(k[0, 0]) * w / width, np.asarray([w / 2, h / 2]))
    return CheckerCalibration(
        intrinsics,
        indices,
        rb,
        [t.ravel() for t in tvecs],
        {
            "method": "checkerboard_camera",
            "label": "Satranç kartıyla kalibre edildi",
            "pattern_inner_corners": list(PATTERN),
            "square_mm": float(square_mm),
            "calibration_views": indices,
            "camera_rms_px": float(rms),
            "board_span_deg": float(span),
            "focal_px_at_reference_size": float(k[0, 0]),
            "reference_size": [width, height],
            "assumption": "Kart ve baş sabit bir cisim gibi birlikte hareket eder. Odak kilitlidir. "
            "Merkez ana nokta, kare piksel ve düşük mercek bozulması varsayılır.",
        },
    )


def detect_checkerboard(observations, square_mm):
    if not np.isfinite(square_mm) or not 3 <= square_mm <= 60:
        raise ValueError("Satranç karesinin kenarı 3–60 mm aralığında olmalı.")
    corners, dims, indices = [], [], []
    for i, obs in enumerate(observations):
        h, w = obs.rgb.shape[:2]
        dims.append((w, h))
        if obs.source != "photo":
            continue
        gray = cv2.cvtColor(obs.rgb, cv2.COLOR_RGB2GRAY)
        ratio = min(1, 1400 / max(w, h))
        small = (
            cv2.resize(gray, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
            if ratio < 1
            else gray
        )
        flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FILTER_QUADS
        ok, pts = cv2.findChessboardCorners(small, PATTERN, flags)
        if not ok:
            continue
        pts = (pts / ratio).astype(np.float32)
        pts = cv2.cornerSubPix(
            gray, pts, (3, 3), (-1, -1), (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.02)
        )
        # For an upright rectangular board, put the horizontal origin on the
        # left. Unmarked checkerboards otherwise admit a 180-degree ambiguity.
        if pts[0, 0, 0] > pts[PATTERN[0] - 1, 0, 0]:
            pts = pts[::-1].copy()
        corners.append(pts)
        indices.append(i)
    return calibrate_corners(corners, dims, indices, float(square_mm))
