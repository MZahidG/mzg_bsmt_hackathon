"""Process labeled local subject folders via the same live service. Never send them off-device."""

import argparse
import json
import mimetypes
import time
import webbrowser
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit
import httpx

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "people",
    type=Path,
    nargs="+",
    help="First argument is Person 1. Each directory must contain front/right45/left45 images.",
)
parser.add_argument("--output", type=Path, default=Path("runtime/jury"))
parser.add_argument("--url", default="http://127.0.0.1:8765")
parser.add_argument("--engine", choices=["auto", "fast", "detail", "hybrid"], default="auto")
parser.add_argument(
    "--open", action="store_true", help="Show each completed model in the local browser."
)
parser.add_argument("--name-prefix", default="Kişi")
args = parser.parse_args()
if urlsplit(args.url).hostname not in ("localhost", "127.0.0.1", "::1"):
    parser.error("Yüz verileri için yerel sunucu adresi gerekli.")
prefix = datetime.now().strftime("%Y%m%d-%H%M%S")
output = args.output / prefix
output.mkdir(parents=True, exist_ok=False, mode=0o700)
formats = {
    "original_glb": "orijinal.glb",
    "json": "degisiklik.json",
    "board": "alti-aci.png",
    "pdf": "degerlendirme.pdf",
}
slots = ["front", "right45", "left45", "right90", "left90", "bottom", "back", "extra", "video"]
with httpx.Client(base_url=args.url, timeout=120, trust_env=False) as c:
    c.get("/api/system/health").raise_for_status()
    for i, folder in enumerate(args.people, 1):
        print(f"{i}. kişi · {folder.name}", flush=True)
        name = f"{args.name_prefix} {i:02d} · {folder.name}"
        session = c.post("/api/sessions", json={"name": name}).raise_for_status().json()["id"]
        start = time.perf_counter()
        for slot in slots:
            accepted = (
                {".mov", ".mp4", ".webm", ".avi"}
                if slot == "video"
                else {".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp"}
            )
            files = sorted(p for p in folder.glob(slot + ".*") if p.suffix.lower() in accepted)
            if not files:
                if slot in slots[:3]:
                    raise SystemExit(slot + " fotoğrafı bulunamadı.")
                continue
            p = files[0]
            mime = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
            with p.open("rb") as fd:
                val = (
                    c.post(
                        "/api/validate",
                        data={"slot": slot, "session_id": session},
                        files={"file": (p.name, fd, mime)},
                    )
                    .raise_for_status()
                    .json()
                )
            if not val["valid"]:
                raise SystemExit(" ".join(val["issues"]))
        j = (
            c.post("/api/reconstruct", json={"session_id": session, "engine": args.engine})
            .raise_for_status()
            .json()["id"]
        )
        stage = None
        while True:
            job = c.get("/api/jobs/" + j).raise_for_status().json()
            if job["stage"] != stage:
                print(job["stage"], flush=True)
                stage = job["stage"]
            if job["status"] == "complete":
                break
            if job["status"] in ("failed", "cancelled"):
                raise SystemExit(job["error"])
            time.sleep(0.15)
        mid = job["model_id"]
        model_url = args.url + "/#model/" + mid
        if args.open:
            webbrowser.open(model_url)
        target = output / f"kisi-{i}"
        target.mkdir(mode=0o700)
        api_wall = time.perf_counter() - start
        model = c.get("/api/models/" + mid).raise_for_status().json()
        for fmt, filename in formats.items():
            response = c.post(
                "/api/models/" + mid + "/export",
                json={"format": fmt, "parameters": {}, "scenario": "Orijinal"},
            ).raise_for_status()
            (target / filename).write_bytes(response.content)
        manifest = dict(
            model_url=model_url,
            session_id=session,
            engine=model["meta"]["engine"],
            api_elapsed_s=api_wall,
            note="API süresi. Jüri süresi ekran kaydındaki ilk yüklemeden düzenlenebilir görüntüye kadardır.",
            timings=model["meta"]["timings"],
            video_frames_used=model["meta"]["video_frames_used"],
        )
        (target / "uretim.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
        print(f"{model_url}  |  {target}  |  API {api_wall:.2f} sn", flush=True)
