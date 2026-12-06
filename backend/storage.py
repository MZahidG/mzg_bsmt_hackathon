import json
import os
import re
import shutil
import threading
from pathlib import Path
from uuid import uuid4

import numpy as np
from PIL import Image
from preprocessing import Observation

ROOT = Path(
    os.environ.get("RHINOVA_DATA", Path(__file__).resolve().parents[1] / "runtime" / "workspaces")
).resolve()
ROOT.mkdir(mode=0o700, exist_ok=True, parents=True)
_LOCKS = {}
_guard = threading.Lock()
ID = re.compile(r"^[a-f0-9]{32}$")
SLOT = re.compile(r"^(front|right45|left45|right90|left90|bottom|back|extra(?:[1-8])?|video)$")


def lock(sid):
    with _guard:
        return _LOCKS.setdefault(sid, threading.RLock())


def session(sid):
    if not ID.fullmatch(sid) or not (ROOT / sid / "session.json").exists():
        raise FileNotFoundError("Çalışma alanı bulunamadı.")
    directory = ROOT / sid
    # Restore the previous capture if the process stopped between the two renames.
    with lock(sid):
        for backup in directory.glob(".previous-*"):
            slot = backup.name.removeprefix(".previous-")
            if SLOT.fullmatch(slot):
                final = directory / "sources" / slot
                if final.exists():
                    shutil.rmtree(backup)
                else:
                    os.replace(backup, final)
    return directory


def model(mid):
    parts = mid.split("-")
    if len(parts) != 2 or not all(ID.fullmatch(p) for p in parts):
        raise FileNotFoundError("Model bulunamadı.")
    directory = session(parts[0]) / "models" / parts[1]
    if not (directory / "manifest.json").exists():
        raise FileNotFoundError("Model bulunamadı.")
    return directory


def check_slot(slot):
    if not SLOT.fullmatch(slot):
        raise ValueError("Geçersiz çekim alanı.")
    return slot


def write_json(path, data):
    tmp = path.with_name("." + uuid4().hex)
    try:
        tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_obs(directory, obs):
    directory.mkdir(parents=True, exist_ok=True)
    Image.fromarray(obs.rgb).save(directory / "image.png", compress_level=2)
    arrays = {"landmarks": obs.landmarks, "matrix": obs.matrix}
    if obs.texture_rgb is not None and obs.texture_transform is not None:
        Image.fromarray(obs.texture_rgb).save(directory / "face-texture.png", compress_level=2)
        arrays["texture_transform"] = np.asarray(obs.texture_transform, dtype=np.float64)
    if obs.scalp_mask is not None:
        arrays["scalp_mask"] = obs.scalp_mask
    np.savez_compressed(directory / "observation.npz", **arrays)
    write_json(directory / "observation.json", obs.public())


def load_obs(directory):
    meta = read_json(directory / "observation.json")
    with (
        np.load(directory / "observation.npz", allow_pickle=False) as data,
        Image.open(directory / "image.png") as image,
    ):
        crop = None
        transform = data.get("texture_transform")
        if transform is not None:
            with Image.open(directory / "face-texture.png") as image_crop:
                crop = np.array(image_crop.convert("RGB"))
        return Observation(
            slot=meta["slot"],
            rgb=np.asarray(image.convert("RGB")).copy(),
            landmarks=data["landmarks"],
            matrix=data["matrix"],
            scalp_mask=data.get("scalp_mask"),
            texture_rgb=crop,
            texture_transform=tuple(transform) if transform is not None else None,
            yaw=meta["yaw"],
            pitch=meta["pitch"],
            source=meta["source"],
            timestamp_s=meta["timestamp_s"],
            frame_index=meta["frame_index"],
            errors=meta["errors"],
            warnings=meta["warnings"],
            metrics=meta["metrics"],
            timings=meta["timings"],
        )


def sources(directory, base):
    items = []
    for path in sorted(directory.glob("*/validation.json")):
        obj = read_json(path)
        slot = path.parent.name
        item = {
            **obj,
            "slot": slot,
            "url": f"{base}/{slot}/image?v={obj['revision']}"
            if (path.parent / "image.png").exists()
            else "",
        }
        items.append(item)
    return items
