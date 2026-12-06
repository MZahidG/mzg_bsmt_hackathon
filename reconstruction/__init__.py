"""RHINOVA's local multi-view reconstruction entry point."""

from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from calibration.checkerboard import detect_checkerboard
from .fast import fit_face, scale_factor, view_weights
from .high_fidelity import refine as refine_detail
from .hybrid import refine as refine_hybrid, select_engine
from .result import ReconstructionResult
from .fast.profile import fit_profiles
from .capture import fit_capture
from geometry.surface import complete_cranium, normals, template
from geometry.nostrils import shape_vestibules
from geometry.cranium import apply_outline, fit_outline, refine_shell
from deformation import DEFORMATION_VERSION

VERSION = "1.10"
ENGINES = {"auto", "fast", "detail", "hybrid"}


def run(
    observations,
    output_dir,
    engine="auto",
    texture_size=1024,
    ipd_mm=None,
    progress=None,
    checker_square_mm=None,
    *,
    skin_cleanup=True,
) -> ReconstructionResult:
    from texture.atlas import sample_atlas, source_inputs
    from texture.relight import fit_light
    from texture.basal import refine_basal_texture
    from texture.photometry import balance_captures
    from texture.nasal_capture import project_nose
    from texture.views import PHOTO_TEXTURE_VERSION, VIEW_SLOTS, bake_views
    from texture.scalp import (
        crown_fit,
        crown_profile,
        match_chart_border,
        project_cranium,
        segment_heads,
    )
    from texture.hair import fit_volume, scalp_basis

    observations = list(observations)
    if len(observations) < 3:
        raise ValueError("Çok açılı çözüm için en az üç geçerli fotoğraf gerekiyor.")
    if any(not ob.ok for ob in observations):
        raise ValueError("Kalite kontrolünden geçmeyen görüntüler var.")
    if engine not in ENGINES:
        raise ValueError("Geçersiz rekonstrüksiyon motoru.")
    if texture_size not in (1024, 2048):
        raise ValueError("Doku çözünürlüğü 1024 veya 2048 olmalı.")
    from preprocessing.vision import COVERAGE_NAMES, coverage, profile_direction

    # Photos may come from any angle: the front plus at least one view of each side.
    photos = [o for o in observations if o.source == "photo"]
    front_seen, sides = coverage(
        [(o.slot, len(o.landmarks) >= 468, o.yaw, profile_direction(o)) for o in photos]
    )
    if not front_seen:
        raise ValueError("Yoğun yüz noktaları ölçülmüş bir ön fotoğraf gerekli.")
    if {"right", "left"} - sides:
        raise ValueError(" ".join(COVERAGE_NAMES[s] + " gerekli." for s in ("right", "left") if s not in sides))
    progress = progress or (lambda percent, stage: None)
    rear_photo = next(
        (o for o in observations if o.slot in ("back", "extra") and o.scalp_mask is not None and "rear" in o.metrics),
        None,
    )
    sparse_profiles = [o for o in observations if profile_direction(o) is not None]
    observations = [o for o in observations if len(o.landmarks) >= 468]
    # Without a dense oblique view the profiles carry the side shape on their own.
    profile_mode = not any(o.source == "photo" and o.slot != "front" and abs(o.yaw) > 19 for o in observations)
    start = perf_counter()
    stage_times = {}
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    progress(10, "Kamera pozları kestiriliyor")
    base, faces, uv = template()
    if checker_square_mm is not None and ipd_mm is not None:
        raise ValueError("Her üretimde tek bir fiziksel kalibrasyon yöntemi seçin.")
    checker = (
        detect_checkerboard(observations, checker_square_mm) if checker_square_mm is not None else None
    )
    vertices, cameras, nose = fit_face(
        observations, base, faces, progress, checker.intrinsics if checker else None, timings=stage_times
    )
    factor, calibration = (
        checker.head_scale(cameras) if checker else scale_factor(observations, cameras, vertices, ipd_mm)
    )
    vertices = vertices * factor
    cameras = [c.scale_world(factor) for c in cameras]
    stage_times["multiview_fit_calibration_s"] = perf_counter() - start

    dense_count = len(observations)
    fit_weights = view_weights(cameras, observations)
    profile_fit = {"accepted": [], "excluded": [], "max_profile_displacement_mm": 0.0}
    if sparse_profiles:
        progress(40, "Tam profil fotoğraflarında göz, ağız ve burun silueti hizalanıyor")
        t_profile = perf_counter()
        vertices, accepted, profile_cameras, profile_fit = fit_profiles(vertices, faces, sparse_profiles)
        observations += accepted
        cameras += profile_cameras
        stage_times["profile_silhouette_fit_s"] = perf_counter() - t_profile
    errors, nose_errors, camera_list = [], [], []
    for i, (cam, obs) in enumerate(zip(cameras, observations)):
        h, w = obs.rgb.shape[:2]
        source_type = "dense_landmarks" if i < dense_count else "profile_silhouette"
        if i < dense_count:
            xy, _ = cam.project(vertices)
            err = np.linalg.norm(xy - obs.landmarks[:468, :2] * [w, h], axis=1)
            errors.extend(err.tolist())
            nose_errors.extend(err[nose].tolist())
            reprojection = float(np.median(err))
        else:
            reprojection = profile_fit["accepted"][i - dense_count]["eye_mouth_reprojection_median_px"]
        camera_list.append(
            {
                "slot": obs.slot,
                "source": obs.source,
                "timestamp_s": obs.timestamp_s,
                "image_size": [w, h],
                "center_px": cam.center.tolist(),
                "focal_px": cam.focal,
                "landmark_fit_weight": float(fit_weights[i]) if i < dense_count else None,
                "focal_source": (
                    "checkerboard"
                    if checker and len(camera_list) in checker.indices
                    else "exif_35mm"
                    if getattr(obs, "focal_px", None)
                    else "image_size_prior"
                ),
                "rotation": cam.rotation.tolist(),
                "translation_mm": cam.translation.tolist(),
                "yaw_deg": (
                    float(obs.yaw)
                    if i < dense_count
                    else profile_fit["accepted"][i - dense_count]["profile_yaw_deg"]
                ),
                "pitch_deg": (
                    float(obs.pitch)
                    if i < dense_count
                    else profile_fit["accepted"][i - dense_count]["profile_pitch_deg"]
                ),
                "pose_source": (
                    obs.metrics.get("poseSource", "mediapipe_rotation")
                    if i < dense_count
                    else "sparse_profile_camera_fit"
                ),
                "observation_type": source_type,
                "reprojection_median_px": reprojection,
            }
        )

    progress(45, "Fotoğraf eşleşmeleri hazırlanıyor")
    clock = perf_counter()
    observations, photometry = balance_captures(vertices, observations, cameras)
    stage_times["photo_balance_s"] = perf_counter() - clock
    clock = perf_counter()
    prepared = source_inputs(observations, cameras, vertices, faces)
    source_arrays = prepared[0]
    stage_times["source_visibility_s"] = perf_counter() - clock
    selected, selection = select_engine(engine, observations)

    detailed_surface = None
    reason = None
    dense = None
    clock = perf_counter()
    if selected in {"hybrid", "detail"}:
        progress(53, "Yüzey ayrıntıları fotoğraflardaki yerel kontrastla eşleştiriliyor")
        try:
            if min(o.rgb.shape[0] for o in observations) < 256:
                raise ValueError("Ayrıntılı eşleme için piksel yoğunluğu yetersiz.")
            refinement = refine_hybrid if selected == "hybrid" else refine_detail
            detailed = refinement(
                vertices, faces, uv, cameras[:dense_count], source_arrays[:dense_count]
            )
            if not detailed[3]["vertices_displaced_over_0_05_mm"]:
                raise ValueError("Bağımsız görüşler ölçülebilir yüzey ayrıntısını desteklemiyor.")
            detailed_surface, dense = detailed[:3], detailed[3]
        except (cv2.error, FloatingPointError, np.linalg.LinAlgError, ValueError) as exc:
            reason = f"Ayrıntı eşlemesi kullanılamadı: {exc}"
            selected = "fast"
    stage_times["dense_refinement_s"] = perf_counter() - clock
    clock = perf_counter()
    atlas, contributions, coverage, source_arrays = sample_atlas(
        vertices,
        faces,
        uv,
        observations,
        cameras,
        texture_size,
        progress,
        skin_cleanup=skin_cleanup,
        prepared=prepared,
        fitted_surface=detailed_surface,
    )
    for cam, share, source, obs in zip(camera_list, contributions, source_arrays, observations):
        cam["texture_contribution_fraction"] = share
        cam["face_detail_fraction"] = source["face_detail_fraction"]
        cam["face_sampling_px_per_model_mm"] = source["face_sampling_px_per_model_mm"]
        cam["face_width_px"] = obs.metrics.get("faceTextureWidthPx", obs.metrics.get("faceWidthPx"))
        if "skin_cleanup" in source:
            cam["skin_cleanup"] = source["skin_cleanup"]
    stage_times["texture_s"] = perf_counter() - clock
    sparse_face_count = len(vertices)
    sparse_head, sparse_faces, sparse_uv, _, sparse_seam = complete_cranium(
        vertices, faces, uv, np.ones(sparse_face_count)
    )
    clock = perf_counter()
    scalp_warning = None
    scalp_observations = list(observations)
    scalp_cameras = list(cameras)
    scalp_sources = list(source_arrays)
    try:
        head_masks = segment_heads(scalp_observations)
    except (RuntimeError, OSError, ValueError, cv2.error) as exc:
        head_masks = [None] * len(observations)
        scalp_warning = "Saç/deri segmentasyonu kullanılamadı: " + str(exc)
    crown_adjust, silhouette_views = crown_fit(
        sparse_head, sparse_face_count, len(sparse_seam), scalp_cameras, head_masks
    )
    sparse_head[:, 1] += crown_adjust * crown_profile(sparse_head, sparse_face_count, len(sparse_seam))
    # Rear lighting and hair pixels are independent of the facial cameras and colour statistics.
    rear = None
    if rear_photo is not None:
        from texture.rear import fit_rear_camera

        rear = fit_rear_camera(rear_photo, sparse_head, sparse_face_count)
        if rear:
            rear_cam, rear_mask, rear_info = rear
            scalp_cameras.append(rear_cam)
            scalp_observations.append(rear_photo)
            head_masks.append(rear_mask)
            scalp_sources.append({"gain": np.ones(3), "quality": 1.0})

    volume, volume_metrics = fit_volume(
        sparse_head, sparse_face_count, len(sparse_seam), scalp_cameras, head_masks
    )
    sparse_head += np.einsum(
        "nmc,m->nc", scalp_basis(sparse_head, sparse_face_count, len(sparse_seam)), volume
    )
    outline, outline_metrics = fit_outline(
        sparse_head,
        sparse_faces,
        sparse_uv,
        sparse_face_count,
        len(sparse_seam),
        scalp_cameras,
        head_masks,
    )
    sparse_head = apply_outline(sparse_head, sparse_uv, sparse_face_count, len(sparse_seam), outline)
    from geometry.profile_head import apply_profile_head, fit_profile_head

    head_profile, head_profile_metrics = fit_profile_head(
        sparse_head, sparse_faces, sparse_face_count, len(sparse_seam), scalp_cameras, head_masks,
        [profile_direction(o) is not None for o in scalp_observations],
    )
    sparse_head = apply_profile_head(sparse_head, sparse_face_count, len(sparse_seam), head_profile)
    from geometry.profile_head import turned_camera

    # Scalp texture only: profile cameras turned about the face so hair from the two
    # profiles lands on the same place of the head (the face keeps its own cameras).
    for index, alpha, pivot in head_profile_metrics.pop("_camera_turns", []):
        if abs(alpha) > 1e-4:
            scalp_cameras[index] = turned_camera(scalp_cameras[index], alpha, pivot)
    if rear:
        # Re-register against the final hair envelope used by the baker.
        final_rear = fit_rear_camera(rear_photo, sparse_head, sparse_face_count)
        if final_rear:
            scalp_cameras[-1], head_masks[-1], rear_info = final_rear
        camera_list.append(rear_info)
    sparse_head, sparse_faces, sparse_uv = refine_shell(
        sparse_head, sparse_faces, sparse_uv, sparse_face_count, len(sparse_seam)
    )
    scalp_support = np.zeros(atlas.shape[:2], dtype=np.float32)
    scalp = project_cranium(
        atlas,
        sparse_head,
        sparse_faces,
        sparse_uv,
        len(faces),
        scalp_observations,
        scalp_cameras,
        head_masks,
        scalp_sources,
        support_atlas=scalp_support,
    )
    if rear_photo is not None:
        back_share = float(scalp["source_weights"][-1]) if rear else 0.0
        scalp["rear_photo"] = {"registered": bool(rear), "scalp_texture_weight": back_share}
        if not rear:
            scalp_warning = (
                "Arka saç konturu kafa modeliyle eşleşmedi. Daha düz bir arka çekim kullanın."
            )
    scalp.update(volume_metrics)
    scalp.update(outline_metrics)
    scalp.update(head_profile_metrics)
    scalp.update(crown_adjust_mm=crown_adjust, silhouette_views=silhouette_views, warning=scalp_warning)
    stage_times["scalp_segmentation_projection_s"] = perf_counter() - clock
    if detailed_surface is not None:
        vertices, faces, uv = detailed_surface
    clock = perf_counter()
    nostril_level_edges = []
    driver_count = len(vertices)
    vertices, faces, uv, cavity_confidence, nostrils = shape_vestibules(
        vertices,
        faces,
        uv,
        atlas,
        source_arrays[:dense_count],
        [o.slot for o in observations[:dense_count]],
        levels=nostril_level_edges,
    )
    stage_times["nostril_detail_s"] = perf_counter() - clock
    progress(91, "Gözlemlenmeyen kafatası bölgesi tahmini olarak tamamlanıyor")
    clock = perf_counter()
    vn = normals(vertices, faces)
    confidence = np.maximum.reduce([np.clip(c.visibility(vertices, vn), 0, 1) for c in cameras])
    confidence = np.minimum(confidence, cavity_confidence)
    facial_vertices = len(vertices)
    vertices, faces, uv, confidence, seam = complete_cranium(vertices, faces, uv, confidence)
    vertices[:, 1] += crown_adjust * crown_profile(vertices, facial_vertices, len(seam))
    vertices += np.einsum("nmc,m->nc", scalp_basis(vertices, facial_vertices, len(seam)), volume)
    vertices = apply_outline(vertices, uv, facial_vertices, len(seam), outline)
    vertices = apply_profile_head(vertices, facial_vertices, len(seam), head_profile)
    vertices, faces, uv = refine_shell(vertices, faces, uv, facial_vertices, len(seam))
    scalp_uv = uv[facial_vertices:]
    sx = np.rint(scalp_uv[:, 0] * (texture_size - 1)).astype(int).clip(0, texture_size - 1)
    sy = np.rint((1 - scalp_uv[:, 1]) * (texture_size - 1)).astype(int).clip(0, texture_size - 1)
    confidence = np.r_[confidence[:facial_vertices], scalp_support[sy, sx]]
    match_chart_border(atlas, uv[seam], scalp_uv[: len(seam)])
    capture_shots = list(zip(observations, cameras))
    vertices, capture_fit = fit_capture(vertices, faces, uv, nostrils, capture_shots)
    try:
        from geometry.eyes import add_eyes

        vertices, faces, uv, confidence, eyes = add_eyes(vertices, faces, uv, confidence)
    except (ValueError, np.linalg.LinAlgError) as exc:
        eyes = {"warning": "Göz derinliği eklenemedi: " + str(exc)}
    clock = perf_counter()
    try:
        from geometry.neck import add_neck
        from texture.scalp import classify_head

        from geometry.neck import shape_submental

        # Seam vertices of the cranium sit right after the face block.
        vertices, submental_drop = shape_submental(vertices, facial_vertices, len(seam))
        vertices, faces, uv, confidence, neck = add_neck(
            vertices, faces, uv, confidence, atlas, cameras, observations, classify_head
        )
        neck["submental_drop_mm"] = round(submental_drop, 1)
    except (RuntimeError, OSError, ValueError, cv2.error, np.linalg.LinAlgError) as exc:
        neck = {"warning": "Boyun eklenemedi: " + str(exc)}
    stage_times["neck_s"] = perf_counter() - clock
    clock = perf_counter()
    head_count = int(neck.get("vertex_start", len(vertices)))
    try:
        from geometry.ears import add_ears
        from texture.scalp import classify_head

        vertices, faces, uv, confidence, ears = add_ears(
            vertices, faces, uv, confidence, atlas, cameras, observations, classify_head, head_count
        )
    except (RuntimeError, OSError, ValueError, cv2.error, np.linalg.LinAlgError) as exc:
        ears = {"warning": "Kulak eklenemedi: " + str(exc)}
    stage_times["ears_s"] = perf_counter() - clock
    if not np.isfinite(vertices).all() or not np.isfinite(uv).all():
        raise ValueError("Mesh geçerli koordinatlar içermiyor.")
    if np.any(faces < 0) or np.max(faces) >= len(vertices):
        raise ValueError("Geçersiz üçgen indeksleri.")
    tri = vertices[faces]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    if area.min() < 1e-9:
        raise ValueError("Mesh dejenere üçgen içeriyor.")
    np.savez_compressed(
        out / "model.npz",
        vertices=vertices.astype("float32"),
        faces=faces.astype("int32"),
        uv=uv.astype("float32"),
        confidence=confidence.astype("float32"),
        detail_driver_count=np.int32(driver_count),
        detail_parents=(
            np.vstack(nostril_level_edges) if nostril_level_edges else np.empty((0, 2), dtype=np.int32)
        ),
        detail_level_counts=np.asarray([len(e) for e in nostril_level_edges], dtype=np.int32),
        seam_face=seam.astype("int32"),
        seam_cranium=np.arange(facial_vertices, facial_vertices + len(seam), dtype="int32"),
        neck_start=np.int32(neck.get("vertex_start", len(vertices))),
        ear_start=np.int32(ears.get("vertex_start", len(vertices))),
    )
    stage_times["mesh_write_s"] = perf_counter() - clock
    progress(94, "Fotoğraf yönlerine göre cilt ve saç dokusu hazırlanıyor")
    clock = perf_counter()
    shots = [
        (obs, cam, mask) for obs, cam, mask in zip(observations, cameras, head_masks)
        if obs.source == "photo" and obs.slot in VIEW_SLOTS
    ]
    nasal_visibility = project_nose(atlas, vertices, faces, uv, capture_shots, skin_cleanup,
                                   nostrils, capture_fit["openings"])
    lining_mask = np.zeros(atlas.shape[:2], np.uint8)
    basal_texture = refine_basal_texture(
        atlas, vertices, faces, uv, zip(observations, cameras), nostrils,
        skin_cleanup=skin_cleanup, lining_mask=lining_mask,
    )
    Image.fromarray(lining_mask).save(out / "view-lining.png", compress_level=2)
    photo_views = bake_views(out, vertices, faces, uv, shots, texture_size, skin_cleanup,
                            lining_mask=lining_mask, nasal_visibility=nasal_visibility,
                            face_limit=facial_vertices)
    stage_times["view_texture_s"] = perf_counter() - clock
    clock = perf_counter()
    Image.fromarray(atlas).save(out / "texture.png", compress_level=2)
    stage_times["mesh_and_atlas_write_s"] = stage_times["mesh_write_s"] + perf_counter() - clock
    stage_times["reconstruction_total_s"] = perf_counter() - start
    return {
        "engine": selected,
        "engine_requested": engine,
        "engine_version": VERSION,
        "deformation_version": DEFORMATION_VERSION,
        "photo_texture_version": PHOTO_TEXTURE_VERSION,
        "photometry": photometry,
        "basal_texture": basal_texture,
        "capture_fit": capture_fit,
        "photo_views": photo_views,
        "photo_light": fit_light(vertices, faces, uv, atlas),
        "face_texture_surface": "refined" if detailed_surface is not None else "sparse",
        "fallback_reason": reason,
        "selection": selection,
        "engine_implementation": "MediaPipe 468 + RHINOVA çok açılı perspektif optimizasyonu",
        "geometry_counts": {
            "vertices": len(vertices),
            "triangles": len(faces),
            "face_vertices": facial_vertices,
            "prior_vertices": len(vertices) - facial_vertices,
        },
        "texture_size": texture_size,
        "skin_cleanup": skin_cleanup,
        "calibration": calibration,
        "timings": stage_times,
        "cameras": camera_list,
        "video_frames_used": sum(o.source == "video" for o in observations),
        "units": "mm",
        "uv_origin": "bottom_left",
        "geometry_axes": "x_right_y_up_z_forward",
        "reprojection_stage": "multiview_fit_before_surface_detail",
        "metrics": {
            "median_landmark_reprojection_px": float(np.median(errors)),
            "median_nose_reprojection_px": float(np.median(nose_errors)),
            "visible_face_atlas_fraction": coverage,
            "minimum_triangle_area_mm2": float(area.min()),
        },
        "dense_refinement": dense,
        "scalp": scalp,
        "profile_fit": profile_fit,
        "capture_mode": "front_profiles" if profile_mode else "front_oblique",
        "neck": neck,
        "ears": {k: v for k, v in ears.items() if k != "vertex_start"},
        "eyes": eyes.get("eyes", eyes),
        "nostrils": nostrils,
        "limitations": [
            "Kafa arkası ile kulak ve saç geometrisi tahminidir. Görünen kafa pikselleri yansıtılır. Görünmeyen bölgeler düşük güvenlidir.",
            "Her çekimin odak kaynağı kamera kaydındadır. Deri altı anatomi bu modelden ölçülemez.",
            "Görüntü düzlemindeki yeniden izdüşüm hatası, 3B yüzeyin fiziksel hata ölçümü değildir.",
        ],
    }
