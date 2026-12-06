"""The JSON-serializable result written by each reconstruction mode."""

from typing import TypedDict


class GeometryCounts(TypedDict):
    vertices: int
    triangles: int
    face_vertices: int
    prior_vertices: int


class CameraResult(TypedDict):
    slot: str
    source: str
    timestamp_s: float | None
    image_size: list[int]
    center_px: list[float]
    focal_px: float
    focal_source: str
    rotation: list[list[float]]
    translation_mm: list[float]
    yaw_deg: float
    pitch_deg: float
    pose_source: str
    observation_type: str
    reprojection_median_px: float | None
    texture_contribution_fraction: float


class ReconstructionResult(TypedDict):
    engine: str
    engine_requested: str
    engine_version: str
    fallback_reason: str | None
    selection: dict[str, float | int]
    engine_implementation: str
    geometry_counts: GeometryCounts
    texture_size: int
    calibration: dict[str, object]
    timings: dict[str, float]
    cameras: list[CameraResult]
    video_frames_used: int
    units: str
    uv_origin: str
    geometry_axes: str
    reprojection_stage: str
    metrics: dict[str, float]
    dense_refinement: dict[str, object] | None
    scalp: dict[str, object]
    profile_fit: dict[str, object]
    nostrils: dict[str, object]
    photometry: dict[str, object]
    limitations: list[str]
