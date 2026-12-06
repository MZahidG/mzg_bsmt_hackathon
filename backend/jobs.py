import os
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import numpy as np
from calibration import apply_length_reference, card_ipd
from preprocessing import validate_set, select_video
from preprocessing.vision import coverage
from .storage import load_obs, lock, read_json, write_json, session

pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="reconstruction")
jobs = {}
jobs_lock = threading.RLock()


class Cancelled(Exception):
    pass


def status(jid):
    with jobs_lock:
        if jid not in jobs:
            raise FileNotFoundError("İş bulunamadı.")
        job = jobs[jid]
        return {k: (v.copy() if isinstance(v, list) else v) for k, v in job.items() if k != "stop"}


def cancel(jid):
    with jobs_lock:
        status(jid)
        jobs[jid]["stop"].set()
    return status(jid)


def active(sid):
    with jobs_lock:
        return any(
            j["session_id"] == sid and j["status"] in ("queued", "running") for j in jobs.values()
        )


def stage(jid, progress, label):
    with jobs_lock:
        j = jobs[jid]
        if j["stop"].is_set():
            raise Cancelled()
        j.update(progress=round(progress, 4), stage=label, status="running")
        if not j["logs"] or j["logs"][-1] != label:
            j["logs"].append(label)


def reconstruct_into(directory, options, progress, points=()):
    from reconstruction import run

    start = time.perf_counter()
    observations = []
    lookup = {}
    for path in sorted((directory / "sources").glob("*/observation.json")):
        obs = load_obs(path.parent)
        lookup[path.parent.name] = obs
        if obs.source == "photo":
            observations.append(obs)
    for point in points:
        key = point["slot"]
        if key not in lookup or not 0 <= point["vertex"] < 468:
            raise ValueError("Fotoğraf veya referans noktası bulunamadı.")
        if point["vertex"] >= len(lookup[key].landmarks):
            raise ValueError(
                "Bu çekimde yoğun yüz noktaları bulunmuyor. Fotoğraf noktası için ön veya çapraz bir çekim seçin."
            )
        lookup[key].landmarks[point["vertex"], :2] = [point["x"], point["y"]]
    issues = validate_set(observations)
    if issues:
        raise ValueError(" ".join(issues))
    video_dir = directory / "sources" / "video"
    frame_seconds = 0
    selected = []
    if (video_dir / "input").exists():
        progress(0.09, "Videodan ek açılar seçiliyor")
        ts = time.perf_counter()
        selected = select_video(
            video_dir / "input",
            photos=observations,
            mirrored=read_json(video_dir / "validation.json")["mirrored"],
        )
        frame_seconds = time.perf_counter() - ts
        observations += selected
    progress(0.16, "Kamera ve yüz noktaları hazırlanıyor")
    ipd = options.get("ipd_mm")
    card = options.get("card")
    card_info = None
    if card:
        ipd, card_info = card_ipd(lookup["front"], card)

    def update(p, label):
        progress(0.16 + 0.72 * min(1, max(0, p / 100)), label)

    result = run(
        observations,
        directory,
        engine=options["engine"],
        texture_size=options["texture_size"],
        ipd_mm=ipd,
        progress=update,
        skin_cleanup=options.get("skin_cleanup", False),
        **(
            {"checker_square_mm": options["checker_square_mm"]}
            if options.get("checker_square_mm") is not None
            else {}
        ),
    )
    if card_info:
        result["calibration"].update(card_info)
    ref = options.get("reference")
    if ref:
        with np.load(directory / "model.npz") as data:
            arrays = dict(data)
        arrays["vertices"] = apply_length_reference(arrays["vertices"], result, ref)
        np.savez_compressed(directory / "model.npz", **arrays)
    result.update(
        engine=result.get("engine_used", result.get("engine", "fast")),
        texture_size=options["texture_size"],
        options=options,
        selected_video_frames=[o.public() for o in selected],
    )
    timings = result.setdefault("timings", {})
    timings["video_s"] = frame_seconds
    timings["photo_decode_s"] = sum(
        o.timings.get("decode_s", 0) for o in observations if o.source == "photo"
    )
    timings["photo_landmark_s"] = sum(
        o.timings.get("landmark_s", 0) for o in observations if o.source == "photo"
    )
    timings["photo_profile_s"] = sum(
        o.timings.get("profile_s", 0) for o in observations if o.source == "photo"
    )
    result["seconds"] = time.perf_counter() - start
    return result


def start_job(sid, options):
    with lock(sid):
        root = session(sid)
        if active(sid):
            raise ValueError("Bu çalışma alanında üretim zaten sürüyor.")
        views = []
        for path in (root / "sources").glob("*/validation.json"):
            info = read_json(path)
            if info.get("valid") and (path.parent / "observation.json").is_file():
                profile = (info.get("metrics") or {}).get("profile") or {}
                direction = None
                if info.get("landmarkCount", 0) < 468 and "outline" in profile:
                    direction = profile.get("direction", {"right90": 1, "left90": -1}.get(info["slot"]))
                views.append((info["slot"], info.get("landmarkCount", 0) >= 468, info.get("yaw", 0), direction))
        front, sides = coverage(views)
        if not front or {"right", "left"} - sides:
            raise ValueError("Ön fotoğrafı ile yüzün sağını ve solunu gösteren birer fotoğraf (her açıdan) doğrulayın.")
        if any(not read_json(p)["valid"] for p in (root / "sources").glob("*/validation.json")):
            raise ValueError("Uygun bulunmayan çekimi değiştirin veya isteğe bağlı alanı kaldırın.")
        jid = uuid4().hex
        with jobs_lock:
            jobs[jid] = dict(
                id=jid,
                session_id=sid,
                status="queued",
                progress=0,
                stage="Sırada",
                logs=[],
                stop=threading.Event(),
            )
        pool.submit(_run, jid, sid, options)
    return status(jid)


def _run(jid, sid, options):
    mid = uuid4().hex
    work = None
    start = time.perf_counter()
    try:
        with lock(sid):
            root = session(sid)
            work = root / "models" / (".build-" + mid)
            work.mkdir(parents=True)
            stage(jid, 0.03, "Doğrulanmış çekimler okunuyor")
            shutil.copytree(root / "sources", work / "sources", copy_function=os.link)
        result = reconstruct_into(work, options, lambda p, t: stage(jid, p, t))
        stage(jid, 0.91, "Orijinal dokulu GLB hazırlanıyor")
        from export import glb

        t = time.perf_counter()
        with np.load(work / "model.npz") as data:
            (work / "original.glb").write_bytes(
                glb(data["vertices"], data["faces"], data["uv"], work / "texture.png", photographic=True)
            )
        result["timings"]["export_s"] = time.perf_counter() - t
        result["seconds"] = time.perf_counter() - start
        result["id"] = sid + "-" + mid
        write_json(work / "manifest.json", result)
        with lock(sid), jobs_lock:
            stage(jid, 0.99, "Model çalışma alanına ekleniyor")
            os.replace(work, root / "models" / mid)
            meta = read_json(root / "session.json")
            meta.update(model_id=result["id"], skin_cleanup=result["skin_cleanup"])
            write_json(root / "session.json", meta)
            jobs[jid].update(status="complete", progress=1.0, stage="Model hazır", model_id=result["id"])
            jobs[jid]["logs"].append("Model hazır")
    except Exception as e:
        with jobs_lock:
            cancelled = isinstance(e, Cancelled)
            message = "İş kullanıcı tarafından iptal edildi." if cancelled else str(e)
            jobs[jid].update(status="cancelled" if cancelled else "failed", stage=message, error=message)
            jobs[jid]["logs"].append(message)
        if not isinstance(e, (ValueError, Cancelled)):
            import traceback

            traceback.print_exc()
    finally:
        if work and work.exists():
            shutil.rmtree(work)
