"""Every first-party module imports.

A module is skipped (never silently passed) only when its import fails on a
heavy OPTIONAL dependency listed in HEAVY_OPTIONAL; the skip reason names it.
"""
from __future__ import annotations

import importlib
import pkgutil
import subprocess
import sys

import pytest

from conftest import PKG, REPO

HEAVY_OPTIONAL = {"torch", "esm", "openmm", "simtk", "pymol", "vina", "meeko",
                  "mdtraj", "boltz", "boltz_api", "umap", "cdlib", "pdbfixer",
                  "openbabel", "mhcflurry", "spaces", "torch_scatter",
                  "torch_geometric", "pytorch_lightning", "lightning"}


def _first_party_modules():
    mods = ["proteoform_analyzer", "proteoform_analyzer.core",
            "proteoform_analyzer.cli", "proteoform_analyzer.gui"]
    for info in pkgutil.walk_packages([str(PKG / "core")],
                                      prefix="proteoform_analyzer.core."):
        mods.append(info.name)
    return sorted(set(mods))


@pytest.mark.parametrize("modname", _first_party_modules())
def test_module_imports(modname):
    try:
        importlib.import_module(modname)
    except ModuleNotFoundError as e:
        root = (e.name or "").split(".")[0]
        if root in HEAVY_OPTIONAL:
            pytest.skip(f"{modname}: needs optional heavy dependency '{root}'")
        raise


def test_core_sequence_step_does_not_need_gradio():
    """core audit L6: the core sequence step must not hard-import Gradio
    (the CLI / Docker CPU image must work without the GUI stack)."""
    code = ("import sys; sys.modules['gradio'] = None; "
            f"sys.path.insert(0, {str(REPO)!r}); "
            "import proteoform_analyzer.core.steps.sequence")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-800:]


def test_tmalign_wrapper_does_not_need_pymol():
    """core audit L1: importing core.steps must not require PyMOL."""
    code = ("import sys; sys.modules['pymol'] = None; "
            f"sys.path.insert(0, {str(REPO)!r}); "
            "import proteoform_analyzer.core.steps.tmalign_wrapper")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-800:]
