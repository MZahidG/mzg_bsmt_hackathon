#!/bin/sh
set -eu
umask 077
cd "$(dirname "$0")/.."
if [ ! -x .venv/bin/uvicorn ] || [ ! -s weights/face_landmarker.task ] ||
   [ ! -s weights/canonical_face_model.obj ] || [ ! -s weights/selfie_multiclass_256x256.tflite ] ||
   [ ! -s weights/face_detection_yunet_2023mar.onnx ]; then
    sh scripts/setup_python.sh
fi
if [ ! -d frontend/node_modules ]; then
    npm ci --prefix frontend
fi
npm run build --prefix frontend
exec scripts/serve_local.sh
