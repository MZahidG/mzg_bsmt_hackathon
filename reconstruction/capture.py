"""Resting nose shape measured in the calibrated photographs."""

from geometry.alar_capture import fit_observed_rims
from geometry.dorsal_capture import fit_oblique_dorsum

CAPTURE_VERSION = 5


def fit_capture(vertices, faces, uv, nostrils, shots, *, previous=None):
    """Run only the stages missing from this immutable rest surface."""
    from geometry.tip_capture import fit_tip_contours
    from geometry.basal_aperture import fit_aperture_entries, fit_basal_apertures, fit_vestibular_walls

    fit = dict(previous or {})
    if fit.get("version", 0) >= CAPTURE_VERSION:
        return vertices, fit
    stills = [(obs, cam) for obs, cam, *_ in shots if obs.source == "photo"]
    if fit.get("version", 0) < 1:
        vertices, fit["dorsum"] = fit_oblique_dorsum(vertices, faces, stills)
        vertices, fit["openings"] = fit_observed_rims(vertices, faces, uv, nostrils, stills)
    if fit.get("version", 0) < 2:
        vertices, fit["tip"] = fit_tip_contours(vertices, faces, stills, uv=uv, nostrils=nostrils)
    if fit.get("version", 0) < 3:
        vertices, fit["base"] = fit_basal_apertures(vertices, faces, uv, nostrils, stills)
    if fit.get("version", 0) < 4:
        vertices, fit["vestibule"] = fit_vestibular_walls(vertices, faces, uv, nostrils, stills)
    vertices, fit["entries"] = fit_aperture_entries(vertices, faces, uv, nostrils, stills)
    fit["version"] = CAPTURE_VERSION
    return vertices, fit
