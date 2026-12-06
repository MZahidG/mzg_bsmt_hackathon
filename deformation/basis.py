"""Compact support interpolation used by the anatomical pose controls."""

import numpy as np


def wendland(distance, radius=1.0):
    """Wendland C² kernel for nonnegative distances, including unreachable vertices."""
    r = np.minimum(distance / radius, 1.0)
    return (1 - r) ** 4 * (1 + 4 * r)
