#!/usr/bin/env bash
# ============================================================================
# Proteoform Analyzer container entrypoint (run under tini as PID 1).
#
#   gui [args...]   (default) Gradio web app:  python /app/app.py [args...]
#                   listens on 0.0.0.0:${PORT:-7860}
#   cli  args...    command-line interface:   python -m proteoform_analyzer.cli args...
#   anything else   exec'd verbatim, e.g. `bash`, `python`, `nvidia-smi`
#
# Relative paths used by the pipeline (results/, input/) resolve against the
# working directory, /app by default (Dockerfile WORKDIR).
# ============================================================================
set -euo pipefail

# Never ZeroGPU inside a container: keep the ESM2 steps on the local device.
export PROTEOFORM_ZEROGPU=0

APP_DIR="${APP_DIR:-/app}"
PYTHON="${PYTHON:-python}"

# Record the mode for the HEALTHCHECK (only the GUI serves HTTP).
record_mode() { printf '%s\n' "$1" > /tmp/proteoform-mode 2>/dev/null || true; }

mode="${1:-gui}"
if [ "$#" -gt 0 ]; then
    shift
fi

case "${mode}" in
    gui)
        record_mode gui
        exec "${PYTHON}" "${APP_DIR}/app.py" "$@"
        ;;
    cli)
        record_mode cli
        exec "${PYTHON}" -m proteoform_analyzer.cli "$@"
        ;;
    *)
        record_mode exec
        exec "${mode}" "$@"
        ;;
esac
