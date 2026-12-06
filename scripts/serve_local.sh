#!/bin/sh
set -eu
umask 077
cd "$(dirname "$0")/.."
exec .venv/bin/python -m uvicorn backend.app:app --host 127.0.0.1 --port "${RHINOVA_PORT:-8765}"
