"""Hugging Face Spaces entry point for the Proteoform Analyzer (ZeroGPU-ready).

This file lives at the *repository root* of the Space. The actual application
code is the ``proteoform_analyzer`` Python package in the sibling folder of the
same name. Hugging Face Spaces automatically runs ``app.py`` at the repo root,
so this module:

  1. imports ``spaces`` *before* torch / CUDA (required by ZeroGPU) and installs
     a no-op shim when ``spaces`` is not available (so the same file runs
     unchanged on a normal machine, in CI, or in a local dry-run);
  2. puts the repo root on ``sys.path`` and imports the package as
     ``proteoform_analyzer`` so the package's relative imports resolve;
  3. builds the Gradio Blocks app, enables the request queue, and launches with
     ZeroGPU-safe settings (``ssr_mode=False``, ``server_name="0.0.0.0"``).

ZeroGPU notes
-------------
ZeroGPU allocates a physical GPU only for the duration of a function decorated
with ``@spaces.GPU``. In this app the only work that runs a torch model *in the
same process* is the ESM2 sequence embedding (UMAP tab) and the ESM2 zero-shot
ddG scorer; those are decorated so they transparently use CUDA on a ZeroGPU
Space and CPU everywhere else. The heavier structure tools (Boltz-2 folding /
docking, RFAntibody, BoltzGen, DiffSBDD) run as *external APIs or subprocesses*
and are therefore not GPU-accelerated by ZeroGPU in-process; configure the Boltz
API key (Space secret ``BOLTZ_API_KEY``) for those, or they skip cleanly. See
DEPLOY_HF_ZEROGPU.md for the full matrix.
"""
from __future__ import annotations


import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
RFANTIBODY_ROOT = PROJECT_ROOT / "proteoform_analyzer" / "_vendored" / "RFantibody"

# RFantibody is an OPTIONAL back-end: when its vendored source is present we put
# it on sys.path so the antibody step can import it; when it is absent the rest
# of the app (sequence/PTM/ESM2/PCN/TM-score/docking/the whole GUI) must still
# start. The antibody step degrades cleanly with a message at run time.
if (RFANTIBODY_ROOT / "src").is_dir():
    sys.path.insert(0, str(RFANTIBODY_ROOT / "src"))

import os
import sys

# ---------------------------------------------------------------------------
# 1) ZeroGPU: ``import spaces`` MUST happen before any torch / CUDA import.
#    When the ``spaces`` package is unavailable (local machine, CI, dry-run),
#    install a minimal shim that provides a no-op ``@spaces.GPU`` decorator so
#    the identical codebase runs without Hugging Face infrastructure.
# ---------------------------------------------------------------------------
try:
    import spaces  # noqa: F401  (import-for-side-effects + decorator source)

    _HAS_SPACES = True
except Exception:  # pragma: no cover - exercised only off-platform
    import types

    def _gpu_noop(*dargs, **dkwargs):
        """Mimic ``spaces.GPU``: usable both bare and with keyword arguments.

        Supports ``@spaces.GPU``, ``@spaces.GPU()`` and
        ``@spaces.GPU(duration=...)`` without requiring the real package.
        """
        # Called as a bare decorator: @spaces.GPU
        if len(dargs) == 1 and callable(dargs[0]) and not dkwargs:
            return dargs[0]

        # Called with arguments: @spaces.GPU(duration=120)
        def _wrap(fn):
            return fn

        return _wrap

    spaces = types.ModuleType("spaces")
    spaces.GPU = _gpu_noop  # type: ignore[attr-defined]
    sys.modules["spaces"] = spaces
    _HAS_SPACES = False

# Make the ESM2 in-process steps GPU-aware only when a real ZeroGPU *runtime* is
# present. A merely-importable ``spaces`` package is NOT a ZeroGPU runtime
# (interface audit #27): the Hugging Face scheduler exports SPACES_ZERO_GPU /
# SPACE_ZERO_GPU on an actual ZeroGPU Space. The package reads PROTEOFORM_ZEROGPU
# (see core/steps/_device.py) to decide whether to move torch models onto CUDA;
# off-platform it stays "cpu" so dry-runs and local installs behave as before.
_ZEROGPU_RUNTIME = bool(
    os.environ.get("SPACES_ZERO_GPU") or os.environ.get("SPACE_ZERO_GPU"))
os.environ.setdefault("PROTEOFORM_ZEROGPU", "1" if _ZEROGPU_RUNTIME else "0")

# ---------------------------------------------------------------------------
# 2) Import the application package. On a Space the repo root holds this app.py
#    plus the proteoform_analyzer/ package folder; adding the repo root to
#    sys.path lets ``import proteoform_analyzer`` resolve with its relative
#    imports intact.
# ---------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from proteoform_analyzer.gui import build_app  # noqa: E402


# ---------------------------------------------------------------------------
# 3) Wrap the ESM2 in-process torch entry points with @spaces.GPU so ZeroGPU
#    allocates a GPU for their duration. This is done by monkey-patching the
#    step modules *after* import; it is a no-op decorator off-platform.
# ---------------------------------------------------------------------------
def _install_gpu_wrappers() -> None:
    import importlib

    for mod_name, fn_name in (
        ("proteoform_analyzer.core.steps.esm2", "_embed_sequences"),
        ("proteoform_analyzer.core.steps.ddg", "_esm2_zeroshot_ddg"),
    ):
        try:
            mod = importlib.import_module(mod_name)
        except Exception as exc:
            print(f"[warn] ZeroGPU: cannot import {mod_name} ({exc})", flush=True)
            continue
        fn = getattr(mod, fn_name, None)
        if fn is None:
            # A rename here silently disables GPU allocation: say so loudly.
            print(f"[warn] ZeroGPU: {mod_name}.{fn_name} not found; that step "
                  "will run on CPU.", flush=True)
            continue
        if getattr(fn, "_zerogpu_wrapped", False):
            continue
        wrapped = spaces.GPU(duration=120)(fn)
        wrapped._zerogpu_wrapped = True  # type: ignore[attr-defined]
        setattr(mod, fn_name, wrapped)


_install_gpu_wrappers()

from pathlib import Path
import subprocess

APP_ROOT = Path(__file__).resolve().parent
RFANTIBODY_ROOT = APP_ROOT / "proteoform_analyzer" / "_vendored" / "RFantibody"

DOWNLOAD_SCRIPT = RFANTIBODY_ROOT / "include" / "download_weights.sh"
WEIGHTS_DIR = RFANTIBODY_ROOT / "weights"

_RFANTIBODY_WEIGHTS = ("RFdiffusion_Ab.pt", "ProteinMPNN_v48_noise_0.2.pt", "RF2_ab.pt")


def ensure_rfantibody_weights():
    """Provision the RFantibody weights, but never block app start-up.

    RFantibody is optional, so a missing vendored tree or a failed download must
    not stop the GUI from launching (interface audit #9). The vendored
    download_weights.sh is a no-op whenever a ``weights/`` directory already
    exists; a fresh checkout ships an EMPTY ``weights/``, so pre-creating it (or
    leaving it in place) means the download never runs (interface audit #8).
    Clear an empty/partial directory first, then let the script create it.
    """
    if os.environ.get("PROTEOFORM_SKIP_WEIGHTS"):
        return  # explicit opt-out (e.g. the CPU Docker image, which has no GPU)
    if not DOWNLOAD_SCRIPT.is_file():
        return  # RFantibody not vendored
    if all((WEIGHTS_DIR / f).is_file() for f in _RFANTIBODY_WEIGHTS):
        return  # already provisioned
    # Remove an empty weights/ so the script's `[ ! -d weights ]` guard passes.
    if WEIGHTS_DIR.is_dir() and not any(WEIGHTS_DIR.iterdir()):
        try:
            WEIGHTS_DIR.rmdir()
        except OSError:
            pass
    try:
        subprocess.run(["bash", str(DOWNLOAD_SCRIPT)],
                       check=True, cwd=str(RFANTIBODY_ROOT))
    except Exception as exc:  # network down, no GPU host, etc.
        print(f"[warn] RFantibody weights not provisioned ({exc}); "
              "the antibody-design step will download them on first use or skip.",
              flush=True)


ensure_rfantibody_weights()

# Build the Gradio app at import time so ``gradio``'s auto-reload and the Spaces
# runtime can both find a module-level ``demo``/``app`` object.
demo = build_app()
demo.queue()  # required for long-running pipeline + ZeroGPU scheduling
app = demo  # alias some tooling looks for


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", "7860")),
        ssr_mode=False,  # ZeroGPU / Spaces requirement
        show_error=True,
    )
