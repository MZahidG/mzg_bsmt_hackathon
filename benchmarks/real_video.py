"""Exercise the photo + video path with independent continuous captures of the same volunteer."""

import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from preprocessing import analyze, select_video, validate_set
from preprocessing.vision import _analyze_rgb
from reconstruction import run

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "runtime/validation/head_motion"


def prepare_photos(path):
    """Extract one real still per target from a separately lit recording of subject 5."""
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError("Parlak ışık kaynak kaydı bulunamadı.")
    chosen = {}
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        for index in range(
            0, min(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), round(fps * 10)), max(1, int(fps / 5))
        ):
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            if not ok:
                continue
            frame = cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            obs = _analyze_rgb(rgb, "extra")
            if not obs.ok or abs(obs.pitch) > 20:
                continue
            for slot, target in (("front", 0), ("right45", 45), ("left45", -45)):
                delta = abs(obs.yaw - target)
                if delta > 18:
                    continue
                score = delta + abs(obs.pitch) * 0.2 - min(1, obs.metrics["sharpness"] / 300)
                if slot not in chosen or score < chosen[slot][0]:
                    chosen[slot] = score, index, rgb
    finally:
        capture.release()
    if len(chosen) < 3:
        raise ValueError("Ayrı kaynak kayıtta üç yeterli açı bulunamadı.")
    observations, frames = [], {}
    for slot, (_, index, rgb) in chosen.items():
        file = DATA / f"{slot}.jpg"
        Image.fromarray(rgb).save(file, quality=95)
        observations.append(analyze(file, slot))
        frames[slot] = index
    errors = validate_set(observations)
    if errors:
        raise ValueError(" ".join(errors))
    return observations, frames


def prepare_clip(path, output):
    """Retain every frame from the first eight seconds at original playback speed."""
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError("Orta ışık kaynak kaydı bulunamadı.")
    fps = capture.get(cv2.CAP_PROP_FPS)
    n = round(8 * fps)
    codec = "avc1"
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*codec), fps, (960, 540))
    if not writer.isOpened():
        codec = "mp4v"
        writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*codec), fps, (960, 540))
    if not writer.isOpened():
        capture.release()
        raise RuntimeError("Kısa test videosu kodlanamadı.")
    try:
        for _ in range(n):
            ok, frame = capture.read()
            if not ok:
                raise ValueError("Video beklenenden erken sonlandı.")
            writer.write(cv2.resize(frame, (960, 540), interpolation=cv2.INTER_AREA))
    finally:
        capture.release()
        writer.release()
    return n, fps, codec


def main():
    photos, indices = prepare_photos(DATA / "subject5-bright.mp4")
    clip = DATA / "rotation.mp4"
    frames, fps, codec = prepare_clip(DATA / "subject5-medium.mp4", clip)
    started = perf_counter()
    selected = select_video(clip, photos)
    selection_s = perf_counter() - started
    if not selected:
        raise ValueError("Videodan yeni bir açı seçilemedi.")
    photo_only, with_video = DATA / "photo_only", DATA / "with_video"
    baseline = run(photos, photo_only, "fast", 1024)
    fitted = run([*photos, *selected], with_video, "fast", 1024)
    a = np.load(photo_only / "model.npz")["vertices"][:468]
    b = np.load(with_video / "model.npz")["vertices"][:468]
    displacement = np.linalg.norm(a - b, axis=1)
    cameras = [cam for cam in fitted["cameras"] if cam["source"] == "video"]
    result = {
        "source": "Gros & Straub 2019 / Mendeley xgg8xcscr5.v1 / volunteer 5 / CC BY 4.0",
        "still_source": "Separate 5/high.MP4 take; JPEG stills extracted, not separate phone photos.",
        "still_frame_indices": indices,
        "clip_source": "5/med.MP4; contiguous start at 0.0 s; resized only",
        "clip_frames": frames,
        "clip_fps": fps,
        "duration_s": round(frames / fps, 4),
        "codec": codec,
        "selected": [
            {
                "index": o.frame_index,
                "second": o.timestamp_s,
                "yaw": round(o.yaw, 2),
                "pitch": round(o.pitch, 2),
            }
            for o in selected
        ],
        "video_texture_fractions": [c["texture_contribution_fraction"] for c in cameras],
        "selection_s": round(selection_s, 4),
        "engine": fitted["engine"],
        "photo_only_s": baseline["timings"],
        "photo_plus_video_s": fitted["timings"],
        "median_observed_face_coordinate_change_estimated_mm": round(float(np.median(displacement)), 4),
    }
    if (
        len(cameras) != len(selected)
        or sum(result["video_texture_fractions"]) <= 0
        or displacement.max() <= 0
    ):
        raise ValueError("Video gözlemlerinin doku ve geometri katkısı doğrulanamadı.")
    target = ROOT / "benchmarks/real_video_metrics.json"
    target.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
