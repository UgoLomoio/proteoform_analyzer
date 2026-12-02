# syntax=docker/dockerfile:1.7
# ============================================================================
# Proteoform Analyzer -- one Dockerfile, two targets (linux/amd64 only)
#
#   docker build --target cpu -t proteoform-analyzer:cpu .
#   docker build --target gpu -t proteoform-analyzer:gpu .      # NVIDIA driver >= 570
#   docker build --target gpu --build-arg DOWNLOAD_WEIGHTS=false -t proteoform-analyzer:gpu .
#
# cpu : GUI + CLI, ESM2 / ThermoMPNN / DiffSBDD on CPU torch 2.8.0, UMAP, PCN
#       (louvain/leiden/infomap), TM-align, P2Rank (OpenJDK 17), Open Babel,
#       AutoDock Vina + meeko, OpenMM + mdtraj, MHCflurry.
# gpu : everything in cpu, but torch 2.8.0+cu128 / torch-scatter pt28cu128 /
#       OpenMM CUDA plugin, plus the RFAntibody Python-3.10 venv built by
#       `uv sync --frozen` from the vendored uv.lock, and (by default) the
#       RFAntibody weights (~750 MB).
#
# ONE CUDA version (12.8): GPU_BASE_IMAGE, docker/requirements-gpu.txt
# (torch channel cu128 + PyG find-links torch-2.8.0+cu128) must change together.
# The CUDA user-space libraries come from torch's nvidia-* wheels, so the
# small `-base-` CUDA image is enough (12.8.1-runtime adds ~2.1 GB compressed
# of duplicate libraries; it is a drop-in alternative via --build-arg).
#
# FoldX is NOT bundled (licence). Mount it read-only at run time:
#   -v "$HOME/foldx:/opt/foldx:ro" -e FOLDX_BINARY=/opt/foldx/foldx
# See README.md, "Docker installation", for compose usage and a checklist.
# ============================================================================

ARG CPU_BASE_IMAGE=ubuntu:22.04
ARG GPU_BASE_IMAGE=nvidia/cuda:12.8.1-base-ubuntu22.04

# ----------------------------------------------------------------------------
# Application source, collected once and reused by both targets. Filtered by
# .dockerignore (no .git, PDFs, venvs, RFantibody outputs/tests/weights, ...).
# ----------------------------------------------------------------------------
FROM scratch AS app-src
COPY app.py /app/app.py
COPY input/ /app/input/
COPY proteoform_analyzer/ /app/proteoform_analyzer/

# ----------------------------------------------------------------------------
# System layer: identical script on both bases (both are Ubuntu 22.04 jammy).
# ----------------------------------------------------------------------------
FROM ${CPU_BASE_IMAGE} AS base-cpu
ARG UV_VERSION=0.13.9
ARG UV_SHA256=a7fbaff2b9a271d85c1bdb540941090fd1ce011797b4abeb48e4dcd39c2471d5
ARG PYTHON_VERSION=3.11.18
ARG PIP_VERSION=26.3
ARG APP_UID=1000
ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python \
    UV_PYTHON_PREFERENCE=only-managed \
    UV_LINK_MODE=copy \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONUNBUFFERED=1
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
COPY docker/install-system.sh /usr/local/sbin/install-system.sh
RUN /usr/local/sbin/install-system.sh

FROM ${GPU_BASE_IMAGE} AS base-gpu
ARG UV_VERSION=0.13.9
ARG UV_SHA256=a7fbaff2b9a271d85c1bdb540941090fd1ce011797b4abeb48e4dcd39c2471d5
ARG PYTHON_VERSION=3.11.18
ARG PIP_VERSION=26.3
ARG APP_UID=1000
ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python \
    UV_PYTHON_PREFERENCE=only-managed \
    UV_LINK_MODE=copy \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONUNBUFFERED=1
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
COPY docker/install-system.sh /usr/local/sbin/install-system.sh
RUN /usr/local/sbin/install-system.sh

# ============================================================================
# Target: cpu
# ============================================================================
FROM base-cpu AS cpu
ARG APP_UID=1000
ARG DOWNLOAD_MHCFLURRY_MODELS=true
ARG PREFETCH_ESM2=false
# /opt/foldx is on PATH: a FoldX directory mounted there (with the binary
# named `foldx` + rotabase.txt) is found without FOLDX_BINARY.
ENV PATH=/opt/venv/bin:/opt/foldx:${PATH} \
    PYTHONPATH=/app \
    MHCFLURRY_DATA_DIR=/opt/mhcflurry \
    TORCH_HOME=/home/app/.cache/torch \
    MPLCONFIGDIR=/home/app/.cache/matplotlib \
    NUMBA_CACHE_DIR=/home/app/.cache/numba \
    WANDB_MODE=disabled \
    GRADIO_ANALYTICS_ENABLED=False \
    GRADIO_SERVER_NAME=0.0.0.0 \
    PROTEOFORM_ZEROGPU=0 \
    PORT=7860

# 1) Python dependencies -- before the source, so code edits keep this layer.
COPY docker/requirements-app.txt docker/requirements-cpu.txt docker/constraints-cpu.txt /opt/requirements/
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install -r /opt/requirements/requirements-cpu.txt \
                          -c /opt/requirements/constraints-cpu.txt \
    && (python -m pip check || echo "WARNING: pip check reported issues (see above)")

# 2) MHCflurry class-I presentation models (MHC-I epitope step).
RUN if [ "${DOWNLOAD_MHCFLURRY_MODELS}" = "true" ]; then \
        mhcflurry-downloads fetch models_class1_presentation \
        && chmod -R a+rX /opt/mhcflurry ; \
    fi

# 3) Optional: bake the ESM2 650M checkpoint (~2.5 GB) into the image.
USER ${APP_UID}:${APP_UID}
RUN if [ "${PREFETCH_ESM2}" = "true" ]; then \
        python -c "import esm; esm.pretrained.esm2_t33_650M_UR50D()" ; \
    fi

# 4) Application source + entrypoint (last: changes most often).
COPY --from=app-src --chown=app:app /app /app
COPY --chmod=0755 docker/entrypoint.sh docker/healthcheck.sh /usr/local/bin/
# app.py provisions RFAntibody weights at start-up unless weights/ is complete;
# the antibody step is GPU-only, so on cpu the attempt only logs a warning.
WORKDIR /app
VOLUME ["/app/results"]
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=10s --start-period=240s --retries=3 \
    CMD ["/usr/local/bin/healthcheck.sh"]
LABEL org.opencontainers.image.title="proteoform-analyzer (cpu)" \
      org.opencontainers.image.description="Proteoform Analyzer GUI + CLI, CPU build" \
      org.opencontainers.image.licenses="MIT"
ENTRYPOINT ["/usr/bin/tini", "--", "/usr/local/bin/entrypoint.sh"]
CMD ["gui"]

# ============================================================================
# Target: gpu
# ============================================================================
FROM base-gpu AS gpu
ARG APP_UID=1000
ARG DOWNLOAD_WEIGHTS=true
ARG DOWNLOAD_MHCFLURRY_MODELS=true
ARG PREFETCH_ESM2=false
ARG RFAB_PYTHON_VERSION=3.10.22
# /opt/foldx is on PATH: a FoldX directory mounted there (with the binary
# named `foldx` + rotabase.txt) is found without FOLDX_BINARY.
ENV PATH=/opt/venv/bin:/opt/foldx:${PATH} \
    PYTHONPATH=/app \
    MHCFLURRY_DATA_DIR=/opt/mhcflurry \
    TORCH_HOME=/home/app/.cache/torch \
    MPLCONFIGDIR=/home/app/.cache/matplotlib \
    NUMBA_CACHE_DIR=/home/app/.cache/numba \
    WANDB_MODE=disabled \
    GRADIO_ANALYTICS_ENABLED=False \
    GRADIO_SERVER_NAME=0.0.0.0 \
    PROTEOFORM_ZEROGPU=0 \
    PORT=7860 \
    RFAB_ROOT=/app/proteoform_analyzer/_vendored/RFantibody

# 1) Python dependencies (CUDA 12.8 torch) -- before the source.
COPY docker/requirements-app.txt docker/requirements-gpu.txt docker/constraints-gpu.txt /opt/requirements/
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install -r /opt/requirements/requirements-gpu.txt \
                          -c /opt/requirements/constraints-gpu.txt \
    && (python -m pip check || echo "WARNING: pip check reported issues (see above)")

# 2) MHCflurry class-I presentation models.
RUN if [ "${DOWNLOAD_MHCFLURRY_MODELS}" = "true" ]; then \
        mhcflurry-downloads fetch models_class1_presentation \
        && chmod -R a+rX /opt/mhcflurry ; \
    fi

# 3) RFAntibody third-party environment: its own CPython 3.10 venv at
#    ${RFAB_ROOT}/.venv (the path core/steps/antibody.py probes), resolved
#    exactly from the vendored uv.lock (torch 2.3.1+cu118, dgl 2.4.0+cu118).
#    --frozen: install the lock as-is (the vendored pyproject's [tool.uv]
#    index was edited after the lock was written; re-locking would drift).
#    Dependencies first (cacheable), the project itself after the source copy.
WORKDIR ${RFAB_ROOT}
COPY proteoform_analyzer/_vendored/RFantibody/pyproject.toml \
     proteoform_analyzer/_vendored/RFantibody/uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv python install "${RFAB_PYTHON_VERSION}" \
    && uv sync --frozen --no-install-project --python "${RFAB_PYTHON_VERSION}" \
    && chmod -R a+rX "${UV_PYTHON_INSTALL_DIR}"

# 4) RFAntibody model weights (~750 MB), behind DOWNLOAD_WEIGHTS. The weights
#    directory is created first: git never ships it (empty + ignored).
#    Owned by `app`, so a DOWNLOAD_WEIGHTS=false image can fill it at run time.
RUN install -d -o app -g app "${RFAB_ROOT}/weights"
USER ${APP_UID}:${APP_UID}
RUN if [ "${DOWNLOAD_WEIGHTS}" = "true" ]; then \
        for f in RFdiffusion_Ab.pt ProteinMPNN_v48_noise_0.2.pt RF2_ab.pt; do \
            [ -s "weights/${f}" ] || curl -fL --retry 5 --retry-delay 10 \
                -o "weights/${f}" "https://files.ipd.uw.edu/pub/RFantibody/${f}" ; \
        done ; \
    fi
# Separate layer on purpose: toggling PREFETCH_ESM2 must not re-download weights.
# hadolint ignore=DL3059
RUN if [ "${PREFETCH_ESM2}" = "true" ]; then \
        python -c "import esm; esm.pretrained.esm2_t33_650M_UR50D()" ; \
    fi

# 5) Application source + entrypoint, then install the RFAntibody project
#    (editable) into its venv now that src/ and include/ are present, and
#    check the console scripts core/steps/antibody.py requires.
COPY --from=app-src --chown=app:app /app /app
COPY --chmod=0755 docker/entrypoint.sh docker/healthcheck.sh /usr/local/bin/
# root again only to install the RFAntibody project into its root-owned venv
USER 0:0
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --python "${RFAB_PYTHON_VERSION}" \
    && .venv/bin/python -c "import rfantibody, torch, dgl; print('rfantibody venv: torch', torch.__version__, '| dgl', dgl.__version__)" \
    && for s in rfdiffusion proteinmpnn rf2 qvscorefile qvextract; do test -x ".venv/bin/${s}"; done
USER ${APP_UID}:${APP_UID}
WORKDIR /app
VOLUME ["/app/results"]
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=10s --start-period=240s --retries=3 \
    CMD ["/usr/local/bin/healthcheck.sh"]
LABEL org.opencontainers.image.title="proteoform-analyzer (gpu)" \
      org.opencontainers.image.description="Proteoform Analyzer GUI + CLI, CUDA 12.8 build with RFAntibody" \
      org.opencontainers.image.licenses="MIT"
ENTRYPOINT ["/usr/bin/tini", "--", "/usr/local/bin/entrypoint.sh"]
CMD ["gui"]
