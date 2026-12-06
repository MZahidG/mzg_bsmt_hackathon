"""Local dense refinement by correspondence-guided multi-view patch matching."""

import cv2
import numpy as np

from geometry.quality import collision_safe
from geometry.surface import constrain_step, laplacian, normals, subdivide


def sample(gray, xy):
    return cv2.remap(
        gray,
        xy[:, 0].astype("float32").reshape(-1, 1),
        xy[:, 1].astype("float32").reshape(-1, 1),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    ).ravel()


def subdivide_surface(vertices, faces, uv):
    """Interpolate curved edges between the fixed, measured landmark positions."""
    vn = normals(vertices, faces)
    linear, refined_faces, refined_uv, pairs = subdivide(vertices, faces, uv)
    a, b = pairs.T
    edge = vertices[b] - vertices[a]
    # Symmetric cubic Hermite midpoint using each endpoint's tangent plane.
    correction = ((edge * vn[b]).sum(1)[:, None] * vn[b] - (edge * vn[a]).sum(1)[:, None] * vn[a]) / 8
    # At occluding folds or very narrow triangles the tangent plane is ambiguous.
    agreement = np.clip((vn[a] * vn[b]).sum(1), 0, 1)
    bound = 0.11 * np.linalg.norm(edge, axis=1)
    gain = agreement * np.minimum(1.0, bound / np.maximum(np.linalg.norm(correction, axis=1), 1e-8))
    target = linear.copy()
    target[len(vertices) :] += gain[:, None] * correction
    curved = constrain_step(linear, target, refined_faces)
    return curved, refined_faces, refined_uv, pairs


def refine(vertices, faces, uv, cameras, sources, confidence_policy=None):
    """Search small offsets along normals. Flat and occluded areas retain the sparse fit."""
    residual_maps = []
    for cam, source in zip(cameras, sources):
        residual_maps.append(source["xy"] - cam.project(vertices)[0])
    linear_vertices = vertices.copy()
    for _ in range(2):
        vertices, faces, uv, pairs = subdivide_surface(vertices, faces, uv)
        linear_vertices = np.vstack([linear_vertices, linear_vertices[pairs].mean(axis=1)])
        residual_maps = [np.vstack([r, r[pairs].mean(axis=1)]) for r in residual_maps]
    vertices = collision_safe(linear_vertices, vertices, faces)
    vn = normals(vertices, faces)
    tangent = np.cross(vn, [0, 1, 0])
    small = np.linalg.norm(tangent, axis=1) < 0.1
    tangent[small] = np.cross(vn[small], [1, 0, 0])
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 0.001)
    bitangent = np.cross(vn, tangent)
    offsets = np.linspace(-2.4, 2.4, 9)
    costs = np.zeros((len(offsets), len(vertices)))
    absolute_gains = np.zeros_like(costs)
    weights = []
    samples = []
    sampling_density = np.array([cam.focal / np.median(s["depth"]) for cam, s in zip(cameras, sources)])
    # A view that resolves the 1.3 mm patch radius has substantially more leverage
    # than an upsampled video frame, regardless of how many similar frames appear.
    sampling_weight = np.clip((sampling_density / 2) ** 2, 0.12, 1)
    for cam, source, xy_delta, density in zip(cameras, sources, residual_maps, sampling_weight):
        xy, z = cam.project(vertices)
        px = xy + xy_delta
        zbuf = source["zbuf"]
        ix, iy = np.rint(px * source["scale"]).astype(int).T
        h, w = source["rgb"].shape[:2]
        visible = (px[:, 0] > 3) & (px[:, 0] < w - 4) & (px[:, 1] > 3) & (px[:, 1] < h - 4)
        visible &= z < zbuf[iy.clip(0, zbuf.shape[0] - 1), ix.clip(0, zbuf.shape[1] - 1)] + 3
        weight = np.clip(cam.visibility(vertices, vn), 0, 1) ** 2 * visible * source["quality"]
        weight *= density
        gray = cv2.cvtColor(source["rgb"], cv2.COLOR_RGB2GRAY).astype("float32") / 255
        # Local brightness centering compensates for different illumination across captures.
        smooth = cv2.GaussianBlur(gray, (0, 0), 4)
        contrast = np.maximum(cv2.GaussianBlur(gray * gray, (0, 0), 4) - smooth * smooth, 0)
        gray = (gray - smooth) / (np.sqrt(contrast) + 0.09)
        # A mark in one image cannot support depth when the other patch is featureless.
        weight *= np.clip((sample(contrast, px) - (1 / 255) ** 2) * 160, 0, 1)
        weights.append(weight)
        samples.append(
            np.asarray(
                [
                    [
                        sample(gray, cam.project(vertices + vn * d + shift)[0] + xy_delta)
                        for shift in (
                            tangent * 1.3,
                            -tangent * 1.3,
                            bitangent * 1.3,
                            -bitangent * 1.3,
                            np.zeros_like(vn),
                        )
                    ]
                    for d in offsets
                ],
                dtype=np.float32,
            )
        )

    total = np.zeros(len(vertices))
    for i in range(len(samples)):
        for j in range(i):
            # Nearly identical views provide little triangulation leverage.
            baseline = np.linalg.norm(cameras[i].rotation[2] - cameras[j].rotation[2])
            weight = weights[i] * weights[j] * min(baseline, 1.0)
            pair_cost = np.minimum(np.abs(samples[i] - samples[j]), 1).mean(axis=1)
            costs += weight[None] * pair_cost
            absolute_gains += weight[None] * np.abs(pair_cost - pair_cost[len(offsets) // 2])
            total += weight
    costs /= np.maximum(total, 0.00001)
    absolute_gains /= np.maximum(total, 0.00001)
    centered_gains = costs[len(offsets) // 2] - costs
    costs += (0.012 * offsets**2)[:, None]
    choice = np.argmin(costs, axis=0)
    gain = costs[len(offsets) // 2] - costs[choice, np.arange(len(vertices))]
    confidence = np.clip(total * 3, 0, 1) * np.clip(gain * 14, 0, 1)
    idx = (choice, np.arange(len(vertices)))
    agreement = np.clip(centered_gains[idx] / np.maximum(absolute_gains[idx], 1e-5), 0, 1)
    confidence *= agreement
    if confidence_policy is not None:
        confidence = confidence_policy(confidence, total)
    # Ambiguous or nearly tied depth hypotheses should not produce full-sized bumps.
    temperature = np.clip(0.056 / np.median(sampling_density), 0.014, 0.07)
    likelihood = np.exp(-(costs - costs.min(axis=0)) / temperature)
    step = ((likelihood * offsets[:, None]).sum(axis=0) / likelihood.sum(axis=0)) * confidence
    step[:468] = 0
    # Smooth only the displacement field; sparse facial landmarks stay anchored.
    lap = laplacian(vertices, faces)
    for _ in range(2):
        step -= 0.32 * (lap @ step)
        step[:468] = 0
    refined = constrain_step(vertices, vertices + vn * step[:, None], faces)
    refined = collision_safe(vertices, refined, faces)
    applied = np.linalg.norm(refined - vertices, axis=1)
    return (
        refined,
        faces,
        uv,
        {
            "method": "multi_view_patch_sweep",
            "surface_interpolation": "bounded_hermite_edge_midpoints",
            "photometric_evidence": "contrast_and_depth_agreement_across_views",
            "candidate_offsets_mm": offsets.tolist(),
            "vertices_displaced_over_0_05_mm": int(np.sum(applied > 0.05)),
            "max_applied_mm": float(applied.max()),
            "supported_dense_fraction": float((total[468:] > 0.05).mean()),
        },
    )
