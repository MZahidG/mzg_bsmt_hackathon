from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from threading import RLock
from time import perf_counter

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from PIL import Image, ImageOps, UnidentifiedImageError
from pillow_heif import register_heif_opener

register_heif_opener()

WEIGHT = Path(__file__).resolve().parents[1] / "weights" / "face_landmarker.task"
REQUIRED = ("front", "right45", "left45")
# Without any 45 degree shot, the two 90 degree profiles stand in for them.
PROFILE_REQUIRED = ("front", "right90", "left90")


def profile_direction(obs):
    """+1 when the nose points to image right (subject's right side), -1 left, None if not a profile."""
    if len(getattr(obs, "landmarks", ())) >= 468:
        return None
    profile = getattr(obs, "metrics", {}).get("profile") or {}
    if "outline" not in profile:
        return None
    return profile.get("direction", {"right90": 1, "left90": -1}.get(obs.slot))


def side_view(obs):
    """An oblique or profile view of the nose, whatever slot it was uploaded in."""
    if obs.slot in ("left45", "right45", "left90", "right90"):
        return True
    return str(obs.slot).startswith("extra") and (
        profile_direction(obs) is not None
        or (len(getattr(obs, "landmarks", ())) >= 468 and abs(getattr(obs, "yaw", 0)) >= 20)
    )


def view_side(slot, dense, yaw, direction=None):
    """Which part of the face a usable photo covers: front, right, left or None."""
    if direction:
        return "right" if direction > 0 else "left"
    if not dense:
        return None
    if abs(yaw) <= 19:
        return "front"
    return "right" if yaw > 0 else "left"


def coverage(views):
    """views: (slot, dense, yaw, profile_direction). Front photo plus both sides, any angles."""
    sides = {view_side(*v) for v in views if v[0] != "front"}
    return {"front"} if any(v[0] == "front" and v[1] for v in views) else set(), sides & {"right", "left"}


COVERAGE_NAMES = {
    "right": "Yüzün sağ tarafını gösteren bir fotoğraf (çapraz, profil veya herhangi bir sağ açı)",
    "left": "Yüzün sol tarafını gösteren bir fotoğraf (çapraz, profil veya herhangi bir sol açı)",
}


def required_slots(slots):
    slots = set(slots)
    if slots & {"right45", "left45"} or not slots & {"right90", "left90"}:
        return REQUIRED
    return PROFILE_REQUIRED
NAMES = {
    "front": "Ön",
    "right45": "Sağ çapraz",
    "left45": "Sol çapraz",
    "right90": "Sağ profil",
    "left90": "Sol profil",
    "bottom": "Alt",
    "back": "Arka saç",
    "extra": "Ek açı",
    "video": "Video karesi",
}
# Positive yaw shows the subject's right cheek (nose points to image right).
YAW = {
    "front": (-19, 19),
    "right45": (23, 70),
    "left45": (-70, -23),
    "right90": (56, 104),
    "left90": (-104, -56),
}
MAX_EDGE = 2048
_model = None
_lock = RLock()


@dataclass
class Observation:
    slot: str
    rgb: np.ndarray
    landmarks: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))
    matrix: np.ndarray = field(default_factory=lambda: np.eye(4))
    yaw: float = 0
    pitch: float = 0
    source: str = "photo"
    timestamp_s: float | None = None
    frame_index: int | None = None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)

    scalp_mask: np.ndarray | None = None
    texture_rgb: np.ndarray | None = None
    texture_transform: tuple[float, float, float, float] | None = None

    @property
    def focal_px(self):
        return self.metrics.get("exifFocalPx")

    @property
    def profile_direction(self):
        return profile_direction(self)

    @property
    def is_rear(self):
        return self.scalp_mask is not None and "rear" in self.metrics

    @property
    def side_view(self):
        return side_view(self)

    @property
    def ok(self):
        profile = self.metrics.get("profile", {})
        return not self.errors and (
            len(self.landmarks) >= 468
            or (self.slot in ("back", "extra") and self.is_rear)
            or (
                self.profile_direction is not None
                and profile.get("source") == "yunet-silhouette"
                and len(profile.get("outline", ())) >= 30
            )
        )

    def public(self):
        return {
            "slot": self.slot,
            "ok": self.ok,
            "source": self.source,
            "timestamp_s": self.timestamp_s,
            "frame_index": self.frame_index,
            "yaw": round(self.yaw, 2),
            "pitch": round(self.pitch, 2),
            "width": self.rgb.shape[1],
            "height": self.rgb.shape[0],
            "landmarkCount": len(self.landmarks),
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "metrics": self.metrics,
            "timings": self.timings,
        }


def warmup():
    global _model
    with _lock:
        if _model is None:
            if not WEIGHT.is_file():
                raise RuntimeError(
                    "Yüz modeli bulunamadı. scripts/setup_python.sh dosyasını çalıştırın."
                )
            options = vision.FaceLandmarkerOptions(
                base_options=python.BaseOptions(
                    model_asset_path=str(WEIGHT), delegate=python.BaseOptions.Delegate.CPU
                ),
                running_mode=vision.RunningMode.IMAGE,
                num_faces=3,
                min_face_detection_confidence=0.45,
                min_face_presence_confidence=0.5,
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=True,
            )
            _model = vision.FaceLandmarker.create_from_options(options)
        return _model


def _load_photo(path, mirrored):
    try:
        with Image.open(path) as image:
            if image.format not in {"JPEG", "PNG", "WEBP", "HEIF"}:
                raise ValueError("JPEG, PNG, WebP veya HEIC biçiminde bir fotoğraf yükleyin.")
            if image.width * image.height > 50_000_000:
                raise ValueError("Fotoğraf 50 megapiksel sınırını aşıyor.")
            if getattr(image, "is_animated", False):
                raise ValueError("Tek kareli bir fotoğraf yükleyin.")
            exif = image.getexif()
            # Cameras generally store the capture tags in the EXIF sub-IFD.
            capture = {**dict(exif), **exif.get_ifd(34665)}
            try:
                focal_35 = float(capture.get(41989, 0))
                digital_zoom = float(capture.get(41988, 0))
            except (TypeError, ValueError, ZeroDivisionError, OverflowError):
                focal_35, digital_zoom = 0, 0
            image = ImageOps.exif_transpose(image)
            if mirrored:
                image = ImageOps.mirror(image)
            image.thumbnail((MAX_EDGE, MAX_EDGE), Image.Resampling.LANCZOS)
            focal_px = None
            if 10 <= focal_35 <= 400 and digital_zoom in (0, 1):
                focal_px = float(np.hypot(*image.size) * focal_35 / np.hypot(36, 24))
            return np.asarray(image.convert("RGB")).copy(), focal_px
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        raise ValueError("Görüntü okunamadı. Geçerli bir JPEG, PNG, WebP veya HEIC seçin.") from exc


def load_rgb(path, mirrored=False):
    return _load_photo(path, mirrored)[0]


def _native_face_texture(path, mirrored, obs):
    """Keep available face pixels from a larger original alongside its calibrated working image."""
    if not obs.ok or len(obs.landmarks) < 468:
        return
    with Image.open(path) as original:
        if max(original.size) <= MAX_EDGE:
            return
        # Match the validated image orientation, including the upload's mirror choice.
        image = ImageOps.exif_transpose(original)
        if mirrored:
            image = ImageOps.mirror(image)
        native = np.array(image.size)
        working = np.array(obs.rgb.shape[1::-1])
        points = obs.landmarks[:468, :2] * native
        margin = np.maximum(12, np.ptp(points, axis=0) * 0.16)
        lo = np.maximum(0, np.floor(points.min(0) - margin).astype(int))
        hi = np.minimum(native, np.ceil(points.max(0) + margin).astype(int) + 1)
        if np.any(hi <= lo):
            return
        # Spend spare native crop pixels on the crown and temples. Enlarge only
        # within the existing sampling budget so the face retains its resolution.
        face_span = np.ptp(points, axis=0)
        extra_lo = np.minimum(lo, np.floor(face_span * [0.24, 0.56]).astype(int))
        extra_hi = np.minimum(native - hi, np.ceil(face_span * [0.24, 0.06]).astype(int))
        room = np.maximum(0, np.maximum(MAX_EDGE, (hi - lo).max()) - (hi - lo))
        amount = min(1.0, float(np.min(room / np.maximum(extra_lo + extra_hi, 1))))
        lo -= np.floor(amount * extra_lo).astype(int)
        hi += np.floor(amount * extra_hi).astype(int)
        crop = image.crop((*lo, *hi)).convert("RGB")
        crop.thumbnail((MAX_EDGE, MAX_EDGE), Image.Resampling.LANCZOS)
        resampling = np.array(crop.size) / (hi - lo)
        scale = native / working * resampling
        if scale.min() <= 1.05:
            return
        offset = (0.5 * native / working - lo) * resampling - 0.5
        obs.texture_rgb = np.array(crop)
        obs.texture_transform = tuple(float(v) for v in (*scale, *offset))
        obs.metrics["faceTextureWidthPx"] = round(float(np.ptp(points[:, 0]) * resampling[0]), 2)


def analyze(path, slot, mirrored=False, *, profile_fallback=True):
    started = perf_counter()
    rgb, focal_px = _load_photo(path, mirrored)
    decoded = perf_counter()
    obs = _analyze_rgb(rgb, slot, profile_fallback=profile_fallback, focal_px=focal_px)
    texture_start = perf_counter()
    _native_face_texture(path, mirrored, obs)
    obs.timings["decode_s"] = round(decoded - started + perf_counter() - texture_start, 6)
    return obs


def _detect(rgb):
    with _lock:
        return warmup().detect(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        )


def _free_angle(obs):
    """A photo uploaded at any angle without a detectable full face: a profile or the back of the head.

    Called after dense face recovery failed.
    """
    from .profile import apply_profile
    from .rear import observe_rear

    started = perf_counter()
    try:
        apply_profile(obs)
    except (cv2.error, RuntimeError, OSError):
        obs.errors.append("Yerel profil algılayıcısı çalıştırılamadı.")
    obs.timings["profile_s"] = round(perf_counter() - started, 6)
    if obs.ok:
        obs.metrics["view"] = "profile"
        return obs
    profile_errors = list(obs.errors)
    if obs.metrics.get("faces", 0) == 0:
        obs.errors.clear()
        obs.metrics.pop("profile", None)
        try:
            observe_rear(obs)
        except (ValueError, RuntimeError, OSError, cv2.error) as exc:
            obs.errors.append(str(exc))
        if obs.ok:
            obs.metrics["view"] = "rear"
            return obs
    obs.errors[:] = profile_errors or [
        "Bu açıda yüz, profil ya da kafa arkası güvenle ölçülemedi. Daha net bir fotoğraf deneyin."
    ]
    return obs


def _analyze_rgb(rgb, slot, *, profile_fallback=True, focal_px=None):
    if slot not in NAMES:
        raise ValueError("Bilinmeyen çekim açısı.")
    obs = Observation(slot=slot, rgb=rgb)
    if focal_px is not None:
        obs.metrics["exifFocalPx"] = round(focal_px, 4)
    h, w = rgb.shape[:2]
    overview = cv2.cvtColor(cv2.resize(rgb, (96, 96), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    if np.mean(overview < 12) > 0.9 or np.mean(overview > 246) > 0.9:
        obs.errors.append("Fotoğraf aşırı karanlık veya parlak. Daha dengeli ışık kullanın.")
    if min(w, h) < 220:
        obs.errors.append("Çözünürlük düşük. Kısa kenarı en az 220 piksel olan bir fotoğraf yükleyin.")
    start = perf_counter()
    result = _detect(rgb)
    obs.timings["landmark_s"] = round(perf_counter() - start, 6)
    count = len(result.face_landmarks)
    obs.metrics["faces"] = count
    if slot == "back":
        if count:
            obs.errors.append("Arka saç çekiminde yüz görünüyor. Başın tam arkasından çekin.")
        if not obs.errors:
            from .rear import observe_rear

            try:
                observe_rear(obs)
            except (ValueError, RuntimeError, OSError, cv2.error) as exc:
                obs.errors.append(str(exc))
        return obs
    if count == 0 and profile_fallback and slot in ("right90", "left90") and not obs.errors:
        from .profile import apply_profile

        started = perf_counter()
        try:
            apply_profile(obs)
        except (cv2.error, RuntimeError, OSError) as exc:
            obs.errors.append(
                "Yerel profil algılayıcısı çalıştırılamadı. Model kurulumunu kontrol edin."
            )
            obs.metrics["profileModelError"] = type(exc).__name__
        obs.timings["profile_s"] = round(perf_counter() - started, 6)
        return obs
    if not count and not obs.errors and slot not in ("left90", "right90"):
        from .localization import recover_dense

        start = perf_counter()
        recovered = recover_dense(obs, _detect)
        recovery_seconds = perf_counter() - start
        obs.timings["landmark_recovery_s"] = round(recovery_seconds, 6)
        obs.timings["landmark_s"] = round(obs.timings["landmark_s"] + recovery_seconds, 6)
        if recovered is not None:
            result, count = recovered, 1
        elif slot == "extra" and profile_fallback:
            return _free_angle(obs)
        elif obs.metrics["faces"] == 1:
            obs.errors.append(
                "Yüz bulundu ancak yüz noktaları güvenilir biçimde ölçülemedi. "
                "Başınızı ve burnunuzu net gösteren bir fotoğraf yükleyin."
            )
            return obs
        else:
            count = obs.metrics["faces"]
    if count != 1:
        obs.errors.append(
            "Yüz bulunamadı. Yüzünüzü kadrajın ortasına alın."
            if count == 0
            else "Birden fazla yüz bulundu. Yalnızca bir kişinin olduğu fotoğraf yükleyin."
        )
        return obs

    if not len(obs.landmarks):
        from .localization import check_additional_faces

        landmarks = np.array([(p.x, p.y, p.z) for p in result.face_landmarks[0]])
        if not obs.errors and slot not in ("left90", "right90"):
            start = perf_counter()
            obs.metrics["faces"] = check_additional_faces(obs, landmarks, _detect)
            check_seconds = perf_counter() - start
            obs.timings["face_count_check_s"] = round(check_seconds, 6)
            obs.timings["landmark_s"] = round(obs.timings["landmark_s"] + check_seconds, 6)
            if obs.metrics["faces"] > 1:
                obs.errors.append(
                    "Birden fazla yüz bulundu. Yalnızca bir kişinin olduğu fotoğraf yükleyin."
                )
                return obs
        if slot in REQUIRED and not obs.errors:
            from .illumination import stabilize_landmarks

            start = perf_counter()
            landmarks = stabilize_landmarks(rgb, landmarks, _detect)
            obs.timings["illumination_landmarks_s"] = round(perf_counter() - start, 6)
            obs.timings["landmark_s"] += obs.timings["illumination_landmarks_s"]
        obs.landmarks = landmarks
        obs.matrix = np.asarray(result.facial_transformation_matrixes[0], dtype=float)
    forward = obs.matrix[:3, 2]
    obs.yaw = float(np.rad2deg(np.arctan2(forward[0], forward[2])))
    obs.pitch = float(np.rad2deg(np.arctan2(forward[1], np.hypot(forward[0], forward[2]))))
    if slot == "extra" and profile_fallback and abs(obs.yaw) > 60 and not obs.errors:
        # Dense face landmarks are unreliable this far round; a measured silhouette is not.
        from .profile import apply_profile

        side = Observation(slot=slot, rgb=rgb, metrics={k: v for k, v in obs.metrics.items() if k == "exifFocalPx"})
        try:
            apply_profile(side)
        except (cv2.error, RuntimeError, OSError):
            side.errors.append("profile")
        if side.ok:
            side.metrics["view"] = "profile"
            side.timings = dict(obs.timings)
            return side
    if slot in YAW:
        lo, hi = YAW[slot]
        if not lo <= obs.yaw <= hi:
            obs.errors.append(
                f"{NAMES[slot]} fotoğrafının açısı uygun değil ({obs.yaw:+.0f}°). "
                f"Hedef aralık {lo:+}° ile {hi:+}°. Aynalı çekim seçimini de kontrol edin."
            )
        if abs(obs.pitch) > 30:
            obs.errors.append("Başınızı düz tutun ve kamerayı göz hizasına getirin.")
    if slot == "bottom" and obs.pitch < 15:
        obs.errors.append("Alt görünüm için kamerayı biraz daha aşağıya alın.")

    points = obs.landmarks[:468, :2]
    mins = points.min(axis=0)
    maxs = points.max(axis=0)
    if np.any(mins < 0.008) or np.any(maxs > 0.992):
        obs.errors.append("Yüz kadraj dışına taşıyor. Alın, çene ve burun tek karede görünmeli.")
    extent = (maxs - mins) * [w, h]
    obs.metrics["faceWidthPx"] = round(float(extent[0]), 2)
    if min(extent) < 96:
        obs.errors.append("Yüzünüzü biraz daha kameraya yaklaştırın.")
    pixel = points * [w, h]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    # Normalize crop scale before measuring focus to keep thresholds stable across cameras.
    region = pixel[[168, 4, 2, 97, 326, 98, 327, 195]]
    pad = max(6, int(max(extent) * 0.045))
    start = np.maximum(0, region.min(axis=0).astype(int) - pad)
    stop = np.minimum([w, h], region.max(axis=0).astype(int) + pad + 1)
    patch = gray[start[1] : stop[1], start[0] : stop[0]]
    if patch.size == 0:
        obs.errors.append("Burun bölgesi görüntü dışında.")
        return obs
    ratio = 96 / max(patch.shape)
    normalized = cv2.resize(
        patch, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA if ratio < 1 else cv2.INTER_LINEAR
    )
    sharpness = float(cv2.Laplacian(normalized, cv2.CV_32F).var())
    exposure = float(np.median(patch))
    obs.metrics.update(sharpness=round(sharpness, 3), brightness=round(exposure, 2))
    if sharpness < 5:
        obs.errors.append("Burun bölgesi bulanık. Lütfen daha net bir fotoğraf yükleyin.")
    elif sharpness < 17:
        obs.warnings.append("Burun bölgesinin netliği düşük.")
    if exposure < 23 or exposure > 242 or np.mean(patch >= 250) > 0.55:
        obs.errors.append(
            "Burun bölgesindeki ışık yetersiz veya çok parlak. Dağınık ışıkta tekrar çekin."
        )
    elif np.mean(patch >= 250) > 0.15:
        obs.warnings.append("Burun bölgesinde parlama var.")
    expression = {c.category_name: c.score for c in result.face_blendshapes[0]}
    if (
        max(
            expression.get(k, 0) for k in ("mouthSmileLeft", "mouthSmileRight", "jawOpen", "mouthPucker")
        )
        > 0.48
    ):
        obs.warnings.append("Nötr bir yüz ifadesi daha tutarlı geometri sağlar.")
    eye_region = pixel[[33, 133, 362, 263, 168]]
    lo = np.maximum(0, eye_region.min(axis=0).astype(int) - pad)
    hi = np.minimum([w, h], eye_region.max(axis=0).astype(int) + pad)
    eye_patch = gray[lo[1] : hi[1], lo[0] : hi[0]]
    if eye_patch.size and (np.mean(eye_patch < 20) > 0.52 or np.mean(eye_patch > 247) > 0.22):
        obs.warnings.append(
            "Göz çevresinde gölge veya parlama var. Gözlük ya da kapanma olup olmadığını kontrol edin."
        )
    return obs


def validate_set(observations):
    photos = [p for p in observations if p.source == "photo"]
    required = {"front"}
    errors = [] if any(p.slot == "front" for p in photos) else ["Ön fotoğrafı eksik."]
    usable = [(p.slot, len(p.landmarks) >= 468, p.yaw, profile_direction(p)) for p in photos if p.ok]
    sides = coverage(usable)[1]
    errors += [COVERAGE_NAMES[s] + " eksik." for s in ("right", "left") if s not in sides]
    for p in photos:
        errors.extend(f"{NAMES.get(p.slot, p.slot)} · {e}" for e in p.errors)
    for a, b in combinations((p for p in photos if p.ok), 2):
        # The optional bottom view can share yaw with front; compare both axes.
        distance = np.hypot(a.yaw - b.yaw, a.pitch - b.pitch)
        if distance < 8:
            title_a = NAMES.get(a.slot, "Ek açı")
            title_b = NAMES.get(b.slot, "Ek açı")
            thumbnail_a = cv2.resize(a.rgb, (40, 40), interpolation=cv2.INTER_AREA)
            thumbnail_b = cv2.resize(b.rgb, (40, 40), interpolation=cv2.INTER_AREA)
            difference = float(cv2.absdiff(thumbnail_a, thumbnail_b).mean())
            if difference < 2.5 or (a.slot in required and b.slot in required):
                errors.append(f"{title_a} ve {title_b} aynı çekim veya aynı poza çok yakın.")
            elif "Bu açı başka bir çekime çok yakın." not in b.warnings:
                b.warnings.append("Bu açı başka bir çekime çok yakın.")
        if (
            "back" not in (a.slot, b.slot)
            and abs(a.metrics.get("brightness", 0) - b.metrics.get("brightness", 0)) > 65
        ):
            warn = "Çekimler arasında belirgin ışık farkı var."
            if warn not in b.warnings:
                b.warnings.append(warn)
    return errors


def video_observation(cap, index, fps, mirrored):
    """Decode one calibrated frame identically for new fits and saved camera replays."""
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
    ok, frame = cap.read()
    if not ok:
        return None
    ratio = min(1, 1024 / max(frame.shape[:2]))
    if ratio < 1:
        frame = cv2.resize(frame, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
    if mirrored:
        frame = cv2.flip(frame, 1)
    obs = _analyze_rgb(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), "video")
    if not obs.ok:
        return None
    obs.source, obs.frame_index, obs.timestamp_s = "video", int(index), round(index / fps, 4)
    return obs


def select_video(path, photos=(), mirrored=False):
    """Sample at most 32 real frames; retain sharp views that fill pose coverage gaps."""
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        h, w = (cap.get(k) for k in (cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FRAME_WIDTH))
        if (
            not cap.isOpened()
            or not np.isfinite(fps)
            or fps <= 0
            or count <= 0
            or min(h, w) < 100
            or h * w > 16_800_000
        ):
            raise ValueError("Video akışı veya kare bilgileri okunamadı.")
        duration = count / fps
        if duration > 20.1:
            raise ValueError("En fazla 20 saniyelik bir video yükleyin; önerilen süre 5–10 saniyedir.")
        candidates = []
        n = min(count, 32, max(3, int(np.ceil(duration * 4))))
        for index in np.unique(np.linspace(0, count - 1, n).astype(int)):
            obs = video_observation(cap, int(index), fps, mirrored)
            if obs is not None:
                candidates.append(obs)
    finally:
        cap.release()

    covered = [(p.yaw, p.pitch) for p in photos if p.ok]
    selected = []
    for obs in sorted(candidates, key=lambda p: p.metrics["sharpness"], reverse=True):
        if all(np.hypot(obs.yaw - yaw, obs.pitch - pitch) >= 10 for yaw, pitch in covered):
            selected.append(obs)
            covered.append((obs.yaw, obs.pitch))
        if len(selected) == 6:
            break
    return sorted(selected, key=lambda p: p.frame_index)
