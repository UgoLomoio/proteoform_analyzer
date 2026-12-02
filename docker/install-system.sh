#!/usr/bin/env bash
# ============================================================================
# Shared system layer for the `base-cpu` and `base-gpu` stages of ../Dockerfile.
# Both bases are Ubuntu 22.04 (jammy), so one package list serves both targets.
#
# Installs:
#   * native tools: Open Babel (`obabel`), AutoDock Vina (`vina`),
#     OpenJDK 17 for P2Rank 2.5.x (requires Java 17-23; jammy's default-jre
#     is OpenJDK 11, which is too old), git (for the xyz2mol git requirement),
#     curl (weights downloads + HEALTHCHECK), tini (PID 1 signal handling);
#   * uv (pinned release tarball, sha256-verified);
#   * CPython ${PYTHON_VERSION} (uv-managed, under /opt/uv-python) and the
#     application venv /opt/venv with a pinned pip;
#   * the unprivileged runtime user `app` (UID/GID ${APP_UID}).
# Required env (set by the Dockerfile): UV_VERSION UV_SHA256 PYTHON_VERSION
#   PIP_VERSION APP_UID UV_PYTHON_INSTALL_DIR
# ============================================================================
set -euo pipefail

: "${UV_VERSION:?}" "${UV_SHA256:?}" "${PYTHON_VERSION:?}" "${PIP_VERSION:?}"
: "${APP_UID:?}" "${UV_PYTHON_INSTALL_DIR:?}"
export DEBIAN_FRONTEND=noninteractive

apt-get update
apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    git \
    tini \
    openjdk-17-jre-headless \
    openbabel \
    autodock-vina \
    libgomp1 \
    libxrender1 \
    libxext6
rm -rf /var/lib/apt/lists/*

# --- uv ---------------------------------------------------------------------
tmp="$(mktemp -d)"
curl -fsSL --retry 5 -o "${tmp}/uv.tar.gz" \
    "https://github.com/astral-sh/uv/releases/download/${UV_VERSION}/uv-x86_64-unknown-linux-gnu.tar.gz"
echo "${UV_SHA256}  ${tmp}/uv.tar.gz" | sha256sum -c -
tar -xzf "${tmp}/uv.tar.gz" -C "${tmp}"
install -m 0755 "${tmp}/uv-x86_64-unknown-linux-gnu/uv" \
                "${tmp}/uv-x86_64-unknown-linux-gnu/uvx" /usr/local/bin/
rm -rf "${tmp}"

# --- Python + application venv ------------------------------------------------
uv python install "${PYTHON_VERSION}"
uv venv --seed --python "${PYTHON_VERSION}" /opt/venv
/opt/venv/bin/python -m pip install --no-cache-dir "pip==${PIP_VERSION}"
chmod -R a+rX "${UV_PYTHON_INSTALL_DIR}" /opt/venv

# --- runtime user + writable directories --------------------------------------
groupadd --gid "${APP_UID}" app
useradd --uid "${APP_UID}" --gid app --create-home --shell /bin/bash app
install -d -o app -g app /app /app/results /app/input \
    /home/app/.cache /home/app/.cache/torch /home/app/.cache/matplotlib \
    /home/app/.cache/numba

# --- sanity checks: fail the build here, not at first use ----------------------
java -version 2>&1 | head -n 1
java -version 2>&1 | grep -q 'version "17' || { echo "P2Rank needs Java 17" >&2; exit 1; }
command -v vina obabel tini git curl uv
/opt/venv/bin/python --version
