#!/usr/bin/env bash
# HEALTHCHECK for the Proteoform Analyzer image. Only the GUI serves HTTP, so
# containers started in `cli` / exec mode (see entrypoint.sh) report healthy.
set -euo pipefail
mode="$(cat /tmp/proteoform-mode 2>/dev/null || true)"
if [ "${mode}" != "gui" ]; then
    exit 0
fi
exec curl -fsS -o /dev/null --max-time 8 "http://127.0.0.1:${PORT:-7860}/"
