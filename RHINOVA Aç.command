#!/bin/sh
set -eu
cd "$(dirname "$0")"
umask 077

port=${RHINOVA_PORT:-8765}
case "$port" in ''|*[!0-9]*) echo "Geçersiz bağlantı noktası." >&2; exit 1;; esac
if [ "$port" -lt 1 ] || [ "$port" -gt 65535 ]; then
    echo "Bağlantı noktası 1 ile 65535 arasında olmalı." >&2
    exit 1
fi
url="http://127.0.0.1:$port"

ready() {
    curl --noproxy '*' -fsS --max-time 2 "$url/api/system/health" 2>/dev/null |
        grep -Eq '"status"[[:space:]]*:[[:space:]]*"ok"' &&
    curl --noproxy '*' -fsS --max-time 2 "$url/" 2>/dev/null |
        grep -q '<title>RHINOVA AI'
}

open_studio() {
    echo "RHINOVA arayüzü hazır. $url"
    open "$url/" || echo "Tarayıcıyı açıp $url adresine gidebilirsiniz."
}

if ready; then
    open_studio
    exit 0
fi
if curl --noproxy '*' -s --max-time 2 "$url/" >/dev/null; then
    echo "$port bağlantı noktasında başka bir hizmet yanıt veriyor. RHINOVA arayüzü açılamadı." >&2
    exit 1
fi

starter=./scripts/serve_local.sh
if [ ! -x .venv/bin/uvicorn ] || [ ! -s frontend/dist/index.html ] ||
   [ ! -s weights/face_landmarker.task ] || [ ! -s weights/canonical_face_model.obj ] ||
   [ ! -s weights/selfie_multiclass_256x256.tflite ] || [ ! -s weights/face_detection_yunet_2023mar.onnx ]; then
    starter=./scripts/start.sh
    echo "İlk kurulum hazırlanıyor. Bu işlem internet bağlantısı gerektirebilir."
fi
echo "RHINOVA başlatılıyor. Kullanırken bu Terminal penceresini açık bırakın."
RHINOVA_PORT="$port" "$starter" &
server_pid=$!
trap 'kill "$server_pid" 2>/dev/null || true; exit 0' HUP INT TERM
while ! ready; do
    if ! kill -0 "$server_pid" 2>/dev/null; then
        echo "RHINOVA başlatılamadı. Hata ayrıntıları bu pencerede gösterilir." >&2
        exit 1
    fi
    sleep 1
done
open_studio
wait "$server_pid"
