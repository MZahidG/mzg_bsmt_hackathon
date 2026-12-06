"""Robust joint multi-view fit in a right-handed, millimetre-scaled head frame."""

from dataclasses import dataclass
from time import perf_counter

import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from geometry.quality import collision_safe
from geometry.surface import constrain_step, laplacian, normals


@dataclass
class Camera:
    rotation: np.ndarray
    translation: np.ndarray
    focal: float
    center: np.ndarray

    def project(self, vertices):
        cam = vertices @ self.rotation.T + self.translation
        depth = np.maximum(cam[:, 2], 1)
        return self.focal * (cam[:, :2] / depth[:, None]) + self.center, depth

    def visibility(self, vertices, vn):
        origin = -self.rotation.T @ self.translation
        rays = origin - vertices
        rays /= np.maximum(np.linalg.norm(rays, axis=1, keepdims=True), 1e-6)
        return np.sum(rays * vn, axis=1)

    def jacobian(self, vertices):
        cam = vertices @ self.rotation.T + self.translation
        ratios = cam[:, :2] / cam[:, 2, None]
        return self.rotation[:2][None] - ratios[:, :, None] * self.rotation[2]

    def scale_world(self, factor):
        return Camera(self.rotation.copy(), self.translation * factor, self.focal, self.center.copy())


def make_camera(vertices, obs, previous=None, intrinsic=None):
    h, w = obs.rgb.shape[:2]
    focal = getattr(obs, "focal_px", None) or (1.35 * max(w, h))
    center = np.array([w / 2, h / 2])
    if intrinsic is not None:
        focal, center = intrinsic
    k = np.array([[focal, 0, center[0]], [0, focal, center[1]], [0, 0, 1.0]])
    px = obs.landmarks[:468, :2] * [w, h]
    # Ignore the movable lip line and eyelids for extrinsic pose.
    ids = np.array(
        [
            1,
            4,
            6,
            8,
            10,
            33,
            54,
            67,
            93,
            98,
            103,
            127,
            132,
            133,
            150,
            152,
            162,
            168,
            172,
            195,
            197,
            234,
            263,
            284,
            297,
            323,
            327,
            332,
            356,
            361,
            362,
            379,
            389,
            397,
            454,
        ]
    )
    xyz, xy = vertices[ids].astype(np.float64), px[ids].astype(np.float64)
    if previous is None:
        ok, rv, tv = cv2.solvePnP(xyz, xy, k, None, flags=cv2.SOLVEPNP_SQPNP)
        if not ok:
            raise ValueError("Kamera pozu çözülemedi.")
    else:
        rv, tv = cv2.Rodrigues(previous.rotation)[0], previous.translation.copy().reshape(3, 1)
    ok, rv, tv = cv2.solvePnP(xyz, xy, k, None, rv, tv, True, flags=cv2.SOLVEPNP_ITERATIVE)
    rot = cv2.Rodrigues(rv)[0]
    model = Camera(rot, tv.ravel(), focal, center)
    predicted, depth = model.project(vertices)
    if (
        not ok
        or np.min(depth) < 10
        or np.median(np.linalg.norm(predicted - px, axis=1)) > 0.14 * max(h, w)
    ):
        raise ValueError("Görüntüler ortak bir kamera geometrisinde hizalanamadı.")
    return model


def view_weights(cameras, observations):
    """Downweight redundant video pixels while retaining support from new angles."""
    is_video = np.array([ob.source == "video" for ob in observations])
    weights = np.ones(len(cameras))
    if not is_video.any() or is_video.all():
        return weights
    axes = np.stack([cam.rotation[2] for cam in cameras])
    distance = np.arccos(np.clip(axes @ axes.T, -1, 1))
    near = np.exp(-0.5 * (distance / np.deg2rad(15)) ** 2)
    density = np.array([cam.focal / max(cam.translation[2], 1) for cam in cameras])
    still_density = np.median(density[~is_video])
    sharpness = np.array([max(1, ob.metrics.get("sharpness", 1)) for ob in observations])
    relative_focus = np.sqrt(sharpness[is_video] / np.median(sharpness[~is_video]))
    precision = np.clip((density[is_video] / still_density) ** 2 * relative_focus, 0.15, 1.6)
    weights[is_video] = precision / near[is_video][:, is_video].sum(axis=1)
    return weights


def fit_face(observations, base, faces, progress, intrinsics=None, timings=None):
    solver_start = perf_counter()
    intrinsics = intrinsics or [None] * len(observations)
    n = len(base)
    lap = laplacian(base, faces)
    # Sobolev-style offset penalty in canonical mm, encourages local coherence.
    reg = sparse.kron(1.1 * (lap.T @ lap) + 0.045 * sparse.eye(n), sparse.eye(3), format="csr")
    current, cameras = base.copy(), [None] * len(observations)
    nose = (abs(base[:, 0]) < 23) & (base[:, 1] > -35) & (base[:, 1] < 27) & (base[:, 2] > 43)
    blocks = np.arange(n + 1, dtype=np.int32)
    solver_seconds = perf_counter() - solver_start
    pose_seconds = 0.0
    for iteration in range(5):
        pose_start = perf_counter()
        cameras = [
            make_camera(current, obs, cam, k) for obs, cam, k in zip(observations, cameras, intrinsics)
        ]
        solver_start = perf_counter()
        pose_seconds += solver_start - pose_start
        vn = normals(current, faces)
        normal_matrix = np.zeros((n, 3, 3))
        rhs = np.zeros_like(current)
        for cam, obs, precision in zip(cameras, observations, view_weights(cameras, observations)):
            h, w = obs.rgb.shape[:2]
            projected, depth = cam.project(current)
            residual = (obs.landmarks[:n, :2] * [w, h] - projected) * depth[:, None] / cam.focal
            visible = np.clip(cam.visibility(current, vn), 0, 1)
            uncertainty = np.linalg.norm(residual, axis=1) / (5.5 if iteration == 0 else 3.2)
            weight = (
                precision
                * (0.02 + 0.98 * visible**1.3)
                * np.where(nose, 1.8, 1)
                / np.maximum(1, uncertainty)
            )
            j = cam.jacobian(current)
            normal_matrix += weight[:, None, None] * np.einsum("nai,naj->nij", j, j)
            rhs += weight[:, None] * np.einsum("nai,na->ni", j, residual)
        data = sparse.bsr_matrix((normal_matrix, blocks[:-1], blocks), shape=(n * 3, n * 3))
        offsets = (current - base).ravel()
        step = spsolve(data.tocsr() + reg, rhs.ravel() - reg @ offsets).reshape(n, 3)
        step *= np.minimum(1, 6 / np.maximum(np.linalg.norm(step, axis=1), 1e-5))[:, None]
        current = constrain_step(base, current + 0.83 * step, faces)
        solver_seconds += perf_counter() - solver_start
        progress(13 + iteration * 4, "Çok açılı yüz ve burun noktaları hizalanıyor")
    current = collision_safe(base, current, faces)
    pose_start = perf_counter()
    cameras = [
        make_camera(current, obs, cam, k) for obs, cam, k in zip(observations, cameras, intrinsics)
    ]
    if timings is not None:
        timings["weighted_face_nose_solver_s"] = solver_seconds
        timings["camera_pose_s"] = pose_seconds + perf_counter() - pose_start
    return current, cameras, nose


def scale_factor(observations, cameras, vertices, ipd_mm):
    if ipd_mm is None:
        return 1.0, {
            "method": "estimated",
            "label": "Tahmini mm",
            "factor": 1.0,
            "reference": "MediaPipe kanonik santimetre ölçeği",
        }
    if not np.isfinite(ipd_mm) or not 30 <= ipd_mm <= 95:
        raise ValueError("Gözbebekleri arası mesafe 30–95 mm aralığında olmalı.")
    centers = []
    for iris, corners in [(468, [33, 133]), (473, [263, 362])]:
        prior = vertices[corners].mean(axis=0)
        center = prior.copy()
        for _ in range(3):
            a, b = [], []
            for cam, obs in zip(cameras, observations):
                if len(obs.landmarks) <= iris:
                    raise ValueError("Göz bebeği noktaları ölçüm için eksik.")
                if np.abs(obs.yaw) > 65:
                    continue
                px = obs.landmarks[iris, :2] * obs.rgb.shape[1::-1]
                predicted, depth = cam.project(center[None])
                a.extend(cam.jacobian(center[None])[0])
                b.extend((px - predicted[0]) * depth[0] / cam.focal)
            a = np.vstack([np.asarray(a).reshape(-1, 3), np.eye(3) * 0.16])
            b = np.r_[b, 0.16 * (prior - center)]
            center += np.linalg.lstsq(a, b, rcond=None)[0]
        centers.append(center)
    distance = float(np.linalg.norm(centers[0] - centers[1]))
    if not 30 < distance < 95:
        raise ValueError("Gözbebekleri üç boyutta güvenle ölçülemedi.")
    factor = float(ipd_mm) / distance
    return factor, {
        "method": "measured_ipd",
        "label": "Ölçülen gözbebekleri arası mesafe",
        "reference_mm": float(ipd_mm),
        "model_reference_before_scaling_mm": distance,
        "factor": factor,
        "pupils_mm": (np.asarray(centers) * factor).tolist(),
    }
