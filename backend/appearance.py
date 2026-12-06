"""Create a photographic revision from immutable captures and the saved, calibrated mesh."""

import hashlib
import os
import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from deformation import DEFORMATION_VERSION
from export import glb
from texture.basal import refine_basal_texture
from texture.photometry import balance_captures
from reconstruction.fast import Camera
from texture.relight import fit_light
from texture.scalp import segment_heads
from texture.views import PHOTO_TEXTURE_VERSION, VIEW_SLOTS, bake_views
from . import storage as st


def _pose(data):
    return Camera(
        np.array(data["rotation"]),
        np.array(data["translation_mm"]),
        data["focal_px"],
        np.array(data["center_px"]),
    )


def _saved_photos(directory, cameras):
    return [
        (st.load_obs(directory / "sources" / st.check_slot(pose["slot"])), _pose(pose))
        for pose in cameras if pose.get("source") == "photo" and pose["slot"] != "back"
    ]


def _masked_photos(shots):
    try:
        masks = segment_heads([obs for obs, _ in shots])
    except (RuntimeError, OSError, ValueError, cv2.error):
        masks = [None] * len(shots)
    return [(obs, cam, mask) for (obs, cam), mask in zip(shots, masks)]


def _inferior_video_shots(directory, meta):
    from preprocessing.vision import video_observation

    poses = [
        c
        for c in meta["cameras"]
        if c.get("source") == "video"
        and c.get("pitch_deg", 0) >= 12
        and c.get("timestamp_s") is not None
    ]
    folder = directory / "sources" / "video"
    if not poses or not (folder / "input").is_file():
        return []
    frame_indices = {
        f["timestamp_s"]: f["frame_index"]
        for f in meta.get("selected_video_frames", [])
        if f.get("frame_index") is not None
    }
    mirrored = st.read_json(folder / "validation.json")["mirrored"]
    cap = cv2.VideoCapture(str(folder / "input"))
    shots = []
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            return []
        for pose in poses:
            time = pose["timestamp_s"]
            obs = video_observation(cap, frame_indices.get(time, round(time * fps)), fps, mirrored)
            if obs is not None and list(obs.rgb.shape[1::-1]) == pose["image_size"]:
                shots.append((obs, _pose(pose)))
    finally:
        cap.release()
    return shots


def _balanced_shots(directory, vertices, meta):
    shots = _saved_photos(directory, meta["cameras"]) + _inferior_video_shots(directory, meta)
    observations = [obs for obs, _ in shots]
    cameras = [cam for _, cam in shots]
    balanced, report = balance_captures(vertices, observations, cameras)
    return list(zip(balanced, cameras)), report


def upgrade(directory, mid, *, update_tools=False):
    # The route holds the workspace lock. Concurrent retries reuse the complete
    # revision, including the frozen landmark/brush settings of this request.
    meta = st.read_json(directory / "manifest.json")
    if meta.get("photo_texture_version", 0) >= PHOTO_TEXTURE_VERSION:
        return mid
    sid = mid.split("-")[0]
    labels = directory / "labels.json"
    label_bytes = labels.read_bytes() if labels.exists() else b""
    tool_version = DEFORMATION_VERSION if update_tools else meta.get("deformation_version", 1)
    key = hashlib.sha256(
        f"{mid}/photo-texture-{PHOTO_TEXTURE_VERSION}/tools-{tool_version}/".encode() + label_bytes
    ).hexdigest()[:32]
    dest = directory.parent / key
    next_mid = f"{sid}-{key}"
    if not dest.exists():
        temp = Path(tempfile.mkdtemp(prefix=".appearance-", dir=directory.parent))
        try:
            with np.load(directory / "model.npz") as mesh:
                v, f, uv = (mesh[k] for k in ("vertices", "faces", "uv"))
                shots, photometry = _balanced_shots(directory, v, meta)
                atlas = _write_photo_surface(directory, temp, v, f, uv, meta, shots,
                                            lining_only=meta.get("photo_texture_version", 0) >= 4)
                (temp / "original.glb").write_bytes(glb(v, f, uv, atlas, photographic=True))
            os.link(directory / "model.npz", temp / "model.npz")
            shutil.copytree(directory / "sources", temp / "sources", copy_function=os.link)
            if label_bytes:
                (temp / "labels.json").write_bytes(label_bytes)
            st.write_json(
                temp / "manifest.json",
                {
                    **meta,
                    "id": next_mid,
                    "tool_parent": mid,
                    "photometry": photometry,
                    "photo_texture_version": PHOTO_TEXTURE_VERSION,
                    "deformation_version": tool_version,
                },
            )
            os.replace(temp, dest)
        finally:
            if temp.exists():
                shutil.rmtree(temp)
    session_file = st.session(sid) / "session.json"
    info = st.read_json(session_file)
    if info.get("model_id") == mid:
        st.write_json(session_file, {**info, "model_id": next_mid})
    return next_mid


def _fit_saved_geometry(arrays, stills, meta):
    """Fit in the same units used by a fresh upload, prior to the user's length reference."""
    from reconstruction.capture import fit_capture

    v = arrays["vertices"]
    reference = meta.get("options", {}).get("reference")
    scale = meta["calibration"]["factor"] if reference else 1.0
    previous = meta.get("capture_fit") or {}
    native = v if scale == 1.0 else v.astype(float) / scale
    shots = stills if scale == 1.0 else [(obs, cam.scale_world(1 / scale)) for obs, cam in stills]
    fitted, report = fit_capture(native, arrays["faces"], arrays["uv"], meta.get("nostrils"),
                                 shots, previous=previous)
    # New stage diagnostics were measured before reference calibration. Earlier
    # stages already carry the calibration of the rest surface we loaded.
    if scale != 1.0:
        for region in ("dorsum", "tip", "base"):
            if region not in previous and "max_displacement_mm" in report.get(region, {}):
                report[region]["max_displacement_mm"] *= scale
    meta["capture_fit"] = report
    return v if np.array_equal(native, fitted) else fitted * scale


def _write_photo_surface(directory, temp, v, f, uv, meta, shots, *, lining_only=False):
    from texture.nasal_capture import project_nose
    from texture.photometry import PHOTOMETRY_VERSION

    cleanup = meta.get("skin_cleanup", False)
    with Image.open(directory / "texture.png") as image:
        atlas = np.array(image.convert("RGB"))
    stills = [(obs, cam) for obs, cam in shots if obs.source == "photo"]
    directional = _masked_photos([(obs, cam) for obs, cam in stills
                                  if obs.slot in VIEW_SLOTS and len(obs.landmarks) >= 468])
    if meta.get("photo_texture_version", 0) < 2:
        # Early models stored a soft blended atlas only. Restore photographic
        # detail over the whole face before recomputing local nasal visibility.
        bake_views(temp, v, f, uv, directional, meta["texture_size"], cleanup, legacy_atlas=atlas)
    if (meta.get("photometry") or {}).get("version", 0) < PHOTOMETRY_VERSION and any(
        getattr(obs, "photometry_calibrated", False) for obs, _ in stills
    ):
        bake_views(temp, v, f, uv, directional, meta["texture_size"], cleanup,
                   legacy_atlas=atlas, balance_legacy=True)
    openings = (meta.get("capture_fit") or {}).get("openings", {})
    visibility = project_nose(atlas, v, f, uv, stills, cleanup, meta.get("nostrils"), openings)
    lining_mask = np.zeros(atlas.shape[:2], np.uint8)
    basal = refine_basal_texture(
        atlas, v, f, uv, shots, meta.get("nostrils"),
        skin_cleanup=cleanup, lining_mask=lining_mask, lining_only=lining_only,
    )
    Image.fromarray(lining_mask).save(temp / "view-lining.png", compress_level=2)
    views = bake_views(temp, v, f, uv, directional, meta["texture_size"], cleanup,
                       lining_mask=lining_mask, nasal_visibility=visibility)
    if not views:
        raise ValueError("Arşivlenmiş çekimlerde doku için görünür yüz alanı bulunamadı.")
    Image.fromarray(atlas).save(temp / "texture.png", compress_level=2)
    meta.update(basal_texture=basal, photo_texture_version=PHOTO_TEXTURE_VERSION,
                photo_views=views, photo_light=fit_light(v, f, uv, atlas))
    return atlas


def _write_capture_surface(directory, temp, v, arrays, meta, shots):
    f, uv = arrays["faces"], arrays["uv"]
    atlas = _write_photo_surface(directory, temp, v, f, uv, meta, shots)
    if reference := meta.get("options", {}).get("reference"):
        from calibration import apply_length_reference
        previous_factor = meta["calibration"]["factor"]
        v = apply_length_reference(v, meta, reference)
        meta["calibration"]["factor"] *= previous_factor
    arrays["vertices"] = v.astype(np.float32)
    np.savez_compressed(temp / "model.npz", **arrays)
    (temp / "original.glb").write_bytes(glb(v, f, uv, atlas, photographic=True))
    meta["deformation_version"] = DEFORMATION_VERSION


def refit_captures(directory, mid):
    """Create a calibrated rest-shape revision on the saved, labeled topology."""
    from reconstruction.capture import CAPTURE_VERSION

    meta = st.read_json(directory / "manifest.json")
    previous_version = (meta.get("capture_fit") or {}).get("version", 0)
    current_texture = meta.get("photo_texture_version", 0) >= PHOTO_TEXTURE_VERSION
    if (previous_version >= CAPTURE_VERSION and current_texture
            and meta.get("deformation_version", 1) >= DEFORMATION_VERSION):
        return mid
    labels = directory / "labels.json"
    label_bytes = labels.read_bytes() if labels.is_file() else b""
    key = hashlib.sha256(
        f"{mid}/capture-{CAPTURE_VERSION}/texture-{PHOTO_TEXTURE_VERSION}/tools-{DEFORMATION_VERSION}/".encode()
        + label_bytes
    ).hexdigest()[:32]
    sid = mid.split("-")[0]
    next_mid = f"{sid}-{key}"
    dest = directory.parent / key
    if not dest.exists():
        temp = Path(tempfile.mkdtemp(prefix=".capture-", dir=directory.parent))
        try:
            with np.load(directory / "model.npz") as mesh:
                arrays = dict(mesh)
            shots, photometry = _balanced_shots(directory, arrays["vertices"], meta)
            v = _fit_saved_geometry(arrays, shots, meta)
            if previous_version and current_texture and np.array_equal(v, arrays["vertices"]):
                # No new image evidence. Keep the exact accepted textures and mesh.
                assets = ["original.glb", "model.npz", "texture.png"]
                assets.extend(path.name for path in directory.glob("view-*.png"))
                for name in assets:
                    os.link(directory / name, temp / name)
            else:
                _write_capture_surface(directory, temp, v, arrays, meta, shots)
            meta["photometry"] = photometry
            meta["deformation_version"] = DEFORMATION_VERSION
            shutil.copytree(directory / "sources", temp / "sources", copy_function=os.link)
            if label_bytes:
                (temp / "labels.json").write_bytes(label_bytes)
            st.write_json(temp / "manifest.json", {**meta, "id": next_mid, "tool_parent": mid})
            os.replace(temp, dest)
        finally:
            if temp.exists():
                shutil.rmtree(temp)
    session = st.session(sid) / "session.json"
    info = st.read_json(session)
    if info.get("model_id") == mid:
        st.write_json(session, {**info, "model_id": next_mid})
    return next_mid
