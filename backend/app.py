from contextlib import asynccontextmanager
from datetime import datetime, timezone
import asyncio
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit
from uuid import uuid4

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, model_validator
from starlette.middleware.gzip import GZipMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from anatomy import anchors
from deformation import DEFORMATION_VERSION, TOOL_IDS
from export import export_data, glb
from measurements import measure
from preprocessing import analyze, warmup
from . import jobs, storage as st
from .hardware import describe
from .models import aperture_endpoints, components, payload, _components, edited_surface

URL_ROOT = Path(__file__).resolve().parents[1]
ENGINE = Literal["auto", "fast", "detail", "hybrid"]


class Schema(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class SessionIn(Schema):
    name: str = Field(default="Yeni çalışma", min_length=1, max_length=100)


class Reference(Schema):
    a: int = Field(ge=0, lt=468)
    b: int = Field(ge=0, lt=468)
    mm: float = Field(gt=0, le=350)


class Card(Schema):
    slot: Literal["front"] = "front"
    corners: list[tuple[float, float]] = Field(min_length=4, max_length=4)
    width_mm: float = Field(gt=1, le=500)
    height_mm: float = Field(gt=1, le=500)


class Build(Schema):
    session_id: str
    engine: ENGINE = "auto"
    texture_size: Literal[1024, 2048] = 1024
    skin_cleanup: bool = True
    ipd_mm: float | None = Field(default=None, ge=30, le=95)
    checker_square_mm: float | None = Field(default=None, ge=3, le=60)
    reference: Reference | None = None
    card: Card | None = None

    @model_validator(mode="after")
    def one_scale(self):
        if (
            sum(v is not None for v in (self.ipd_mm, self.card, self.reference, self.checker_square_mm))
            > 1
        ):
            raise ValueError("Tek bir ölçek yöntemi seçin.")
        return self


class Edit(Schema):
    parameters: dict[str, float] = Field(default_factory=dict, max_length=12)
    sides: dict[str, Literal["both", "left", "right"]] = Field(default_factory=dict, max_length=12)


class Export(Edit):
    format: Literal["glb", "original_glb", "obj", "json", "csv", "pdf", "board", "png"]
    scenario: str = Field(default="Senaryo A", max_length=100)


class PhotoPoint(Schema):
    slot: str
    vertex: int = Field(ge=0, lt=468)
    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)


class Brush(Schema):
    vertex: int = Field(ge=0)
    mm: float = Field(ge=1, le=35)
    strength: float = Field(ge=-1, le=1)


class Labels(Schema):
    brushes: dict[str, list[Brush]] | None = None
    landmarks: dict[str, int] | None = None
    radii: dict[str, float] | None = None
    ridge: list[int] | None = Field(default=None, max_length=80)
    photo_points: list[PhotoPoint] | None = Field(default=None, max_length=160)


@asynccontextmanager
async def lifespan(_app):
    warmup()
    from texture.scalp import segmenter, WEIGHT

    if WEIGHT.is_file():
        segmenter()
    yield


app = FastAPI(title="RHINOVA AI", version="1.10", lifespan=lifespan, docs_url=None, redoc_url=None)
app.add_middleware(GZipMiddleware, minimum_size=4000, compresslevel=2)
app.add_middleware(
    TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "[::1]", "testserver"]
)


@app.middleware("http")
async def local_requests(request: Request, call_next):
    origin = request.headers.get("origin")
    if origin and urlsplit(origin).hostname not in ("127.0.0.1", "localhost", "::1", "testserver"):
        return JSONResponse({"detail": "Bu servis yalnız yerel çalışma alanına açıktır."}, 403)
    if request.method in ("POST", "PUT", "PATCH"):
        length = request.headers.get("content-length")
        limit = 170 * 1024**2 if "multipart/" in request.headers.get("content-type", "") else 2 * 1024**2
        if not length and "transfer-encoding" in request.headers:
            return JSONResponse({"detail": "Dosya uzunluğu gerekli."}, 411)
        if length and (not length.isdigit() or int(length) > limit):
            return JSONResponse({"detail": "Yükleme boyutu sınırı aşıldı."}, 413)
    response = await call_next(request)
    if request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
    return response


@app.exception_handler(FileNotFoundError)
async def not_found(request, exc):
    return JSONResponse({"detail": "İstenen dosya veya çalışma alanı bulunamadı."}, 404)


@app.exception_handler(ValueError)
async def invalid(request, exc):
    return JSONResponse({"detail": str(exc)}, 422)


@app.get("/api/system/health")
def health():
    return {"status": "ok", "local": True, "version": app.version}


@app.get("/api/system/hardware")
def hardware():
    return describe()


@app.post("/api/sessions")
def new_session(body: SessionIn):
    sid = uuid4().hex
    directory = st.ROOT / sid
    directory.mkdir(mode=0o700)
    (directory / "sources").mkdir()
    info = dict(
        id=sid,
        name=body.name.strip() or "Yeni çalışma",
        model_id=None,
        created_at=datetime.now(timezone.utc).isoformat(),
    )
    st.write_json(directory / "session.json", info)
    return info


def session_info(sid):
    with st.lock(sid):
        d = st.session(sid)
        return {
            **st.read_json(d / "session.json"),
            "sources": st.sources(d / "sources", f"/api/sessions/{sid}/sources"),
        }


@app.get("/api/sessions")
def list_sessions():
    result = []
    for p in st.ROOT.glob("*/session.json"):
        try:
            result.append(session_info(p.parent.name))
        except FileNotFoundError:
            pass
    return {"sessions": sorted(result, key=lambda v: v["created_at"], reverse=True)}


@app.get("/api/sessions/{sid}")
def get_session(sid: str):
    return session_info(sid)


def editable(sid):
    if jobs.active(sid):
        raise HTTPException(409, "Üretim sürüyor. İşlemin bitmesini bekleyin veya iptal edin.")


@app.delete("/api/sessions/{sid}")
def delete_session(sid: str):
    with st.lock(sid):
        d = st.session(sid)
        editable(sid)
        shutil.rmtree(d)
        _components.cache_clear()
        with jobs.jobs_lock:
            for jid in [k for k, v in jobs.jobs.items() if v["session_id"] == sid]:
                del jobs.jobs[jid]
    return Response(status_code=204)


@app.delete("/api/sessions/{sid}/sources/{slot}")
def delete_source(sid: str, slot: str):
    with st.lock(sid):
        d = st.session(sid) / "sources" / st.check_slot(slot)
        editable(sid)
        if d.exists():
            shutil.rmtree(d)
    return Response(status_code=204)


@app.get("/api/sessions/{sid}/sources/{slot}/image")
def source_image(sid: str, slot: str):
    return media(st.session(sid) / "sources" / st.check_slot(slot) / "image.png")


def media(path):
    if not path.is_file():
        raise FileNotFoundError()
    return FileResponse(path, media_type="image/png")


def read_upload(file, path, slot):
    video = slot == "video"
    mime = file.content_type or ""
    allowed = (
        ("video/mp4", "video/quicktime", "video/webm", "video/x-m4v", "video/x-msvideo")
        if video
        else ("image/jpeg", "image/png", "image/webp", "image/heic", "image/heif")
    )
    if mime != "application/octet-stream" and mime not in allowed:
        raise ValueError("Dosya türü seçilen çekim alanıyla uyuşmuyor.")
    size = 0
    with path.open("wb") as output:
        while chunk := file.file.read(1024**2):
            size += len(chunk)
            if size > (160 if video else 25) * 1024**2:
                raise ValueError("Video sınırı 160 MB, fotoğraf sınırı 25 MB.")
            output.write(chunk)
    if size == 0:
        raise ValueError("Dosya boş.")
    if video:
        with path.open("rb") as stream:
            header = stream.read(24)
        if not (
            header[4:8] == b"ftyp"
            or header[:4] == bytes.fromhex("1a45dfa3")
            or (header[:4] == b"RIFF" and header[8:12] == b"AVI ")
        ):
            raise ValueError("Video dosyasının içeriği okunamadı.")


@app.post("/api/validate")
def validate(
    session_id: str = Form(), slot: str = Form(), file: UploadFile = File(), mirrored: bool = Form(False)
):
    import cv2

    with st.lock(session_id):
        d = st.session(session_id)
        editable(session_id)
        slot = st.check_slot(slot)
        if slot == "extra" and (d / "sources" / "extra").exists():
            slot = next(
                (f"extra{i}" for i in range(1, 9) if not (d / "sources" / f"extra{i}").exists()), ""
            )
            if not slot:
                raise ValueError("En fazla dokuz ek açı saklanabilir.")
        final = d / "sources" / slot
        tmp = Path(tempfile.mkdtemp(prefix=".upload-", dir=d))
        info = dict(
            valid=False, revision=uuid4().hex, slot=slot, issues=[], warnings=[], mirrored=mirrored
        )
        try:
            try:
                raw = tmp / "input"
                read_upload(file, raw, slot)
                if slot == "video":
                    cap = cv2.VideoCapture(str(raw))
                    try:
                        fps = cap.get(cv2.CAP_PROP_FPS)
                        count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
                        width, height = (
                            cap.get(cv2.CAP_PROP_FRAME_WIDTH),
                            cap.get(cv2.CAP_PROP_FRAME_HEIGHT),
                        )
                        if (
                            not cap.isOpened()
                            or fps <= 0
                            or not 0 < count / fps <= 20.1
                            or min(width, height) < 100
                            or width * height > 16_800_000
                            or not cap.read()[0]
                        ):
                            raise ValueError("Geçerli, 20 saniyeden kısa bir dönüş videosu seçin.")
                        info.update(valid=True, duration_s=count / fps)
                    finally:
                        cap.release()
                else:
                    obs = analyze(raw, "extra" if slot.startswith("extra") else slot, mirrored)
                    info.update(obs.public(), valid=obs.ok, issues=obs.errors)
                    st.save_obs(tmp, obs)
                    raw.unlink()
            except ValueError as exc:
                info["issues"] = [str(exc)]
                (tmp / "input").unlink(missing_ok=True)
            info["slot"] = slot
            st.write_json(tmp / "validation.json", info)
            backup = d / (".previous-" + slot)
            if final.exists():
                os.replace(final, backup)
            try:
                os.replace(tmp, final)
            except OSError:
                if backup.exists():
                    os.replace(backup, final)
                raise
            if backup.exists():
                shutil.rmtree(backup)
        finally:
            if tmp.exists():
                shutil.rmtree(tmp)
        return {
            **info,
            "url": f"/api/sessions/{session_id}/sources/{slot}/image?v={info['revision']}"
            if (final / "image.png").exists()
            else "",
        }


@app.post("/api/reconstruct")
def reconstruct(body: Build):
    return jobs.start_job(body.session_id, body.model_dump(exclude={"session_id"}))


@app.get("/api/jobs/{jid}")
def get_job(jid: str):
    return jobs.status(jid)


@app.post("/api/jobs/{jid}/cancel")
def stop_job(jid: str):
    return jobs.cancel(jid)


@app.get("/api/jobs/{jid}/events")
async def events(jid: str, request: Request):
    jobs.status(jid)

    async def stream():
        last = None
        while not await request.is_disconnected():
            current = jobs.status(jid)
            if current != last:
                yield "data: " + json.dumps(current, ensure_ascii=False) + "\n\n"
                last = current
            if current["status"] in ("complete", "cancelled", "failed"):
                break
            await asyncio.sleep(0.15)

    return StreamingResponse(
        stream(), media_type="text/event-stream", headers={"X-Accel-Buffering": "no"}
    )


@app.post("/api/video/extract")
def extract_preview(body: Build):
    from preprocessing import select_video

    with st.lock(body.session_id):
        d = st.session(body.session_id) / "sources"
        v = d / "video"
        if not (v / "input").exists():
            raise ValueError("Önce bir video yükleyin.")
        frames = select_video(
            v / "input",
            [st.load_obs(p.parent) for p in d.glob("*/observation.json")],
            st.read_json(v / "validation.json")["mirrored"],
        )
        return {"frames": [o.public() for o in frames]}


@app.get("/api/models/{mid}")
def get_model(mid: str):
    with st.lock(mid.split("-")[0]):
        return payload(st.model(mid), mid)


@app.get("/api/models/{mid}/sources/{slot}/image")
def model_image(mid: str, slot: str):
    return media(st.model(mid) / "sources" / st.check_slot(slot) / "image.png")


@app.get("/api/models/{mid}/texture")
def texture(mid: str):
    return media(st.model(mid) / "texture.png")


@app.get("/api/models/{mid}/appearance/{slot}")
def appearance_image(mid: str, slot: Literal["front", "right45", "left45", "bottom", "coverage", "lining"]):
    return media(st.model(mid) / f"view-{slot}.png")


@app.post("/api/models/{mid}/upgrade-appearance")
def upgrade_appearance(mid: str):
    from .appearance import upgrade

    sid = mid.split("-")[0]
    with st.lock(sid):
        directory = st.model(mid)
        editable(sid)
        return {"id": upgrade(directory, mid)}


@app.post("/api/models/{mid}/upgrade-basal")
def upgrade_basal(mid: str):
    from texture.views import PHOTO_TEXTURE_VERSION
    from .appearance import upgrade

    sid = mid.split("-")[0]
    with st.lock(sid):
        source = st.model(mid)
        editable(sid)
        if st.read_json(source / "manifest.json").get("photo_texture_version", 0) >= PHOTO_TEXTURE_VERSION:
            return upgrade_tools(mid)
        return {"id": upgrade(source, mid, update_tools=True)}


@app.post("/api/models/{mid}/fit-captures")
def fit_captures(mid: str):
    from .appearance import refit_captures

    sid = mid.split("-")[0]
    with st.lock(sid):
        directory = st.model(mid)
        editable(sid)
        return {"id": refit_captures(directory, mid)}


@app.post("/api/models/{mid}/upgrade-tools")
def upgrade_tools(mid: str):
    """Make a new edit revision of the same photographed surface; replay keeps the old revision."""
    from PIL import Image
    from texture.relight import fit_light

    sid = mid.split("-")[0]
    with st.lock(sid):
        source = st.model(mid)
        editable(sid)
        meta = st.read_json(source / "manifest.json")
        if meta.get("deformation_version", 1) >= DEFORMATION_VERSION:
            return {"id": mid}
        labels = source / "labels.json"
        label_bytes = labels.read_bytes() if labels.exists() else b""
        ident = hashlib.sha256(f"{mid}/{DEFORMATION_VERSION}/".encode() + label_bytes).hexdigest()[:32]
        dest = source.parent / ident
        new_mid = sid + "-" + ident
        if not dest.exists():
            temp = Path(tempfile.mkdtemp(prefix=".tool-upgrade-", dir=source.parent))
            try:
                for file in (source / "model.npz", source / "texture.png", *source.glob("view-*.png")):
                    os.link(file, temp / file.name)
                shutil.copytree(source / "sources", temp / "sources", copy_function=os.link)
                if label_bytes:
                    (temp / "labels.json").write_bytes(label_bytes)
                with np.load(temp / "model.npz") as mesh, Image.open(temp / "texture.png") as photo:
                    v, f, uv = (mesh[key] for key in ("vertices", "faces", "uv"))
                    light = fit_light(v, f, uv, np.asarray(photo.convert("RGB")))
                    (temp / "original.glb").write_bytes(glb(v, f, uv, temp / "texture.png", photographic=True))
                st.write_json(temp / "manifest.json", {
                    **meta, "id": new_mid, "tool_parent": mid,
                    "deformation_version": DEFORMATION_VERSION, "photo_light": light,
                })
                os.replace(temp, dest)
            finally:
                if temp.exists():
                    shutil.rmtree(temp)
        session_file = st.session(sid) / "session.json"
        info = st.read_json(session_file)
        if info.get("model_id") == mid:
            st.write_json(session_file, {**info, "model_id": new_mid})
        return {"id": new_mid}


@app.post("/api/models/{mid}/deform")
def edit(mid: str, body: Edit):
    v, _, _, _, _, result, factor = edited_surface(st.model(mid), body.parameters, body.sides)
    return {
        "vertices": result.tolist(),
        "safety_fraction": factor,
        "displacement_mm": np.linalg.norm(result - v, axis=1).tolist(),
    }


@app.get("/api/models/{mid}/measurements")
def baseline_measurements(mid: str):
    return measurements(mid, Edit())


@app.post("/api/models/{mid}/measurements")
def measurements(mid: str, body: Edit):
    directory = st.model(mid)
    v, _, _, marks, _, result, factor = edited_surface(directory, body.parameters, body.sides)
    return {**measure(v, result, marks, apertures=aperture_endpoints(directory)), "safety_fraction": factor}


@app.post("/api/models/{mid}/landmarks")
def update_labels(mid: str, body: Labels):
    sid = mid.split("-")[0]
    with st.lock(sid):
        directory = st.model(mid)
        editable(sid)
        label_file = directory / "labels.json"
        labels = st.read_json(label_file) if label_file.exists() else {}
        new = body.model_dump(exclude_none=True)
        proposed = {**labels, **new}
        v, faces, _, _, _, _ = components(directory)
        marks = anchors(proposed.get("landmarks"), len(v))
        if np.linalg.norm(v[marks["pronasale"]] - v[marks["nasion"]]) < 1:
            raise ValueError("Burun ucu ile kök ayrı noktalar olmalı.")
        measure(v, v, marks)
        if any(k not in TOOL_IDS or not 0.4 <= r <= 2 for k, r in proposed.get("radii", {}).items()):
            raise ValueError("Fırça yarıçapı 0,4–2,0 arasında olmalı.")
        brushes = proposed.get("brushes", {})
        face_count = st.read_json(directory / "manifest.json")["geometry_counts"]["face_vertices"]
        if (
            set(brushes) - TOOL_IDS
            or any(len(strokes) > 96 for strokes in brushes.values())
            or any(s["vertex"] >= face_count for strokes in brushes.values() for s in strokes)
        ):
            raise ValueError("Fırça yüz bölgesine uygulanabilir. Araç başına en fazla 96 iz saklanır.")
        if any(i < 0 or i >= 468 for i in proposed.get("ridge", [])):
            raise ValueError("Sırt eğrisi için yüz üzerinde nokta seçin.")
        if new.get("photo_points", []) != labels.get("photo_points", []) and "photo_points" in new:
            # A corrected reconstruction is a new model. Preserve all original uploads/meshes.
            root = st.session(sid)
            ident = uuid4().hex
            temp = Path(tempfile.mkdtemp(prefix=".refit-", dir=root / "models"))
            try:
                shutil.copytree(directory / "sources", temp / "sources", copy_function=os.link)
                meta = jobs.reconstruct_into(
                    temp,
                    st.read_json(directory / "manifest.json")["options"],
                    lambda p, t: None,
                    proposed["photo_points"],
                )
                with np.load(temp / "model.npz") as data:
                    (temp / "original.glb").write_bytes(
                        glb(data["vertices"], data["faces"], data["uv"], temp / "texture.png", photographic=True)
                    )
                mid = sid + "-" + ident
                meta.update(id=mid, parent_model=directory.name)
                st.write_json(temp / "manifest.json", meta)
                st.write_json(temp / "labels.json", proposed)
                directory = root / "models" / ident
                os.replace(temp, directory)
                info = st.read_json(root / "session.json")
                st.write_json(root / "session.json", {**info, "model_id": mid, "skin_cleanup": meta["skin_cleanup"]})
            finally:
                if temp.exists():
                    shutil.rmtree(temp)
        else:
            st.write_json(label_file, proposed)
        return payload(directory, mid)


@app.post("/api/models/{mid}/export")
def export(mid: str, body: Export):
    with st.lock(mid.split("-")[0]):
        directory = st.model(mid)
        v, f, uv, marks, tools, after, factor = edited_surface(directory, body.parameters, body.sides)
        measurements = measure(v, after, marks, apertures=aperture_endpoints(directory))
        meta = st.read_json(directory / "manifest.json")
        labels = st.read_json(directory / "labels.json") if (directory / "labels.json").exists() else {}
        report = dict(
            schema_version=1,
            model_id=mid,
            safety_fraction=factor,
            geometry_sha256=hashlib.sha256(v.tobytes()).hexdigest(),
            engine=meta["engine"],
            engine_version=meta["engine_version"],
            deformation_version=meta.get("deformation_version", 1),
            photo_texture_version=meta.get("photo_texture_version", 0),
            vestibule_source=(meta.get("basal_texture") or {}).get("vestibule_source", {}),
            capture_fit=meta.get("capture_fit"),
            photometry=meta.get("photometry"),
            seconds=meta["seconds"],
            calibration=meta["calibration"],
            scenario=body.scenario,
            parameters=body.parameters,
            sides=body.sides,
            units={t["id"]: t["unit"] for t in tools},
            landmarks=marks,
            landmark_coordinates_mm={k: v[i].tolist() for k, i in marks.items()},
            labels=labels,
            measurements=measurements,
            video_frames=meta.get("selected_video_frames", []),
            timings=meta["timings"],
            limitations=meta["limitations"],
        )
        content, mime, ext = export_data(body.format, directory, v, after, f, uv, report, measurements)
        return Response(
            content,
            media_type=mime,
            headers={"Content-Disposition": f'attachment; filename="RHINOVA-{mid[-8:]}.{ext}"'},
        )


# A production build and API share one local origin. Vite proxies /api during development.
dist = URL_ROOT / "frontend" / "dist"
if dist.is_dir():
    app.mount("/", StaticFiles(directory=dist, html=True), name="studio")
