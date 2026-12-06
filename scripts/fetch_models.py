"""Download verified public models at setup time. Runtime inference is offline."""

import hashlib
import os
from pathlib import Path
import tempfile
from urllib.request import urlopen

WEIGHTS = Path(__file__).resolve().parents[1] / "weights"
ASSETS = {
    "face_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
        3758596,
    ),
    "selfie_multiclass_256x256.tflite": (
        "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/1/selfie_multiclass_256x256.tflite",
        "c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0",
        16371837,
    ),
    "face_detection_yunet_2023mar.onnx": (
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/48b10fa505aeb51fbd127fc60a5c660040e823b7/"
        "models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
        232589,
    ),
    "canonical_face_model.obj": (
        "https://raw.githubusercontent.com/google-ai-edge/mediapipe/v0.10.21/mediapipe/modules/face_geometry/data/canonical_face_model.obj",
        "8bac80443397e113f41a8b565ea72c59390bc031d9defab289dba7bc0c54e618",
        45999,
    ),
}


def main():
    WEIGHTS.mkdir(exist_ok=True)
    for name, (url, expected, size) in ASSETS.items():
        path = WEIGHTS / name
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == expected:
            print(f"{name} doğrulandı.")
            continue
        with urlopen(url, timeout=60) as src:
            data = src.read(size + 1)
        if len(data) != size or hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"{name} dosya bütünlüğü doğrulanamadı.")
        with tempfile.NamedTemporaryFile(dir=WEIGHTS, delete=False) as tmp:
            tmp.write(data)
        os.replace(tmp.name, path)
        print(f"{name} indirildi ve doğrulandı.")


if __name__ == "__main__":
    main()
