"""Blend detailed measurements with the sparse surface according to cross-view evidence."""

import numpy as np
import psutil

from reconstruction.high_fidelity import refine as refine_surface


def select_engine(requested, observations):
    available = psutil.virtual_memory().available / 2**30
    sharpness = float(np.median([obs.metrics.get("sharpness", 0) for obs in observations]))
    spread = float(np.ptp([obs.yaw for obs in observations]))
    selection = {
        "available_gib": round(available, 2),
        "median_sharpness": round(sharpness, 2),
        "yaw_coverage_deg": round(spread, 2),
        "views": len(observations),
    }
    if requested == "auto":
        sufficient = len(observations) >= 3 and available >= 2 and sharpness >= 17 and spread >= 60
        requested = "hybrid" if sufficient else "fast"
    return requested, selection


def weight_with_sparse_prior(confidence, view_support):
    return confidence * np.clip(view_support, 0, 1)


def refine(vertices, faces, uv, cameras, sources):
    return refine_surface(
        vertices, faces, uv, cameras, sources, confidence_policy=weight_with_sparse_prior
    )
