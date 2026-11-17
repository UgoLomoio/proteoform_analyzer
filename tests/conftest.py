"""Shared fixtures for the ProteoformAnalyzer smoke/regression suite.

Every test here is OFFLINE: no UniProt, RCSB, Boltz, MD, docking or model
download is ever triggered. Mature-chain auto-detection (a UniProt call) is
disabled on every config a test builds, and the bundled FASTA files under
``input/`` are used as the sequence source.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
PKG = REPO / "proteoform_analyzer"
INPUT = REPO / "input"
TMALIGN = PKG / "_vendored" / "tmalign_exe" / "TMalign_cpp"

if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


requires_gradio = pytest.mark.skipif(not has_module("gradio"),
                                     reason="gradio not installed")


def read_fasta(uid: str) -> str:
    lines = (INPUT / f"{uid}.fasta").read_text().splitlines()
    return "".join(l.strip() for l in lines[1:] if l.strip())


@pytest.fixture
def make_paths(tmp_path):
    """Build the standard results tree for a config under tmp_path."""
    def _make(config):
        from proteoform_analyzer.core.pipeline import _make_paths
        config.work_dir = str(tmp_path / "work")
        config.input_dir = str(INPUT)
        config.mature_auto_detect = False
        return _make_paths(config)
    return _make


# --------------------------------------------------------------------------
# Synthetic CA-only PDB writer (ideal alpha-helix geometry)
# --------------------------------------------------------------------------
AA3 = {"A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS", "Q": "GLN",
       "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE", "L": "LEU", "K": "LYS",
       "M": "MET", "F": "PHE", "P": "PRO", "S": "SER", "T": "THR", "W": "TRP",
       "Y": "TYR", "V": "VAL"}


def helix_ca(n: int, origin=(0.0, 0.0, 0.0)) -> np.ndarray:
    """CA coordinates of an ideal alpha helix along z (3.6 res/turn)."""
    i = np.arange(n)
    t = np.deg2rad(100.0) * i
    xyz = np.stack([2.3 * np.cos(t), 2.3 * np.sin(t), 1.5 * i], axis=1)
    return xyz + np.asarray(origin)


def rotate(xyz: np.ndarray, deg: float, axis=(1.0, 0.0, 0.0)) -> np.ndarray:
    """Rotate coordinates about their own centroid."""
    a = np.asarray(axis, float)
    a /= np.linalg.norm(a)
    th = np.deg2rad(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    R = np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K
    c = xyz.mean(0)
    return (xyz - c) @ R.T + c


def write_ca_pdb(path, chains: dict, start_resnum: int = 1) -> str:
    """chains = {chain_id: (sequence, coords)} -> CA-only PDB with TER per chain."""
    serial = 1
    with open(path, "w") as fh:
        for cid, (seq, xyz) in chains.items():
            for k, (aa, (x, y, z)) in enumerate(zip(seq, xyz)):
                fh.write(f"ATOM  {serial:5d}  CA  {AA3[aa]:<3} {cid}"
                         f"{start_resnum + k:4d}    {x:8.3f}{y:8.3f}{z:8.3f}"
                         f"  1.00  0.00           C\n")
                serial += 1
            fh.write("TER\n")
        fh.write("END\n")
    return str(path)
