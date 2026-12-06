#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
umask 077
mkdir -p runtime/recordings
target="runtime/recordings/uretim-$(date +%Y%m%d-%H%M%S).mov"
echo "Ana ekran kaydı başlıyor. Menü çubuğundaki durdur düğmesiyle bitirin. Dosya: $target"
exec /usr/sbin/screencapture -v -D 1 -k "$target"
