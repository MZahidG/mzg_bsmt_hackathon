#!/bin/sh
set -eu
umask 077
cd "$(dirname "$0")/.."
sh scripts/setup_python.sh
npm ci --prefix frontend
npm run build --prefix frontend
