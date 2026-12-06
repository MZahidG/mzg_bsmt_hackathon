#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
if command -v uv >/dev/null 2>&1; then
    UV_BIN=uv
else
    if [ ! -x .uv/bin/uv ]; then
        python3 -m venv .uv
        .uv/bin/python -m pip install --disable-pip-version-check uv==0.9.18
    fi
    UV_BIN=.uv/bin/uv
fi
if [ ! -x .venv/bin/python ]; then
    "$UV_BIN" venv --python 3.11 .venv
fi
"$UV_BIN" pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python scripts/fetch_models.py
