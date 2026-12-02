"""TM-score step compares ALL chains (core audit C1) and its fallback applies
the Bio.PDB transform correctly (C2). Uses the vendored TMalign_cpp."""
from __future__ import annotations

import os
import subprocess

import numpy as np
import pytest

from conftest import TMALIGN, helix_ca, rotate, write_ca_pdb
from proteoform_analyzer.core.steps import tmscore

SEQ_A = "AELKKLLEELKKKAEELLKKAEELLKKLAE"   # 30 residues
SEQ_B = "VDKLLKEAEKLLKEAEKVLKEAEKLLKEGG"   # 30 residues

needs_binary = pytest.mark.skipif(not (TMALIGN.exists() and os.access(TMALIGN, os.X_OK)),
                                  reason="vendored TMalign_cpp missing or not executable")


@pytest.fixture
def two_chain_pair(tmp_path):
    """Reference: two helices side by side. Model: chain A identical, chain B
    rotated 60 deg about its centroid. A chain-A-only comparison gives 1.0."""
    a = helix_ca(30)
    b = helix_ca(30, origin=(10.0, 0.0, 0.0))
    ref = write_ca_pdb(tmp_path / "ref.pdb", {"A": (SEQ_A, a), "B": (SEQ_B, b)})
    mob = write_ca_pdb(tmp_path / "mob.pdb", {"A": (SEQ_A, a),
                                              "B": (SEQ_B, rotate(b, 60.0, (1, 0, 0)))})
    return ref, mob


@needs_binary
def test_ca_writer_and_binary_read_all_chains(two_chain_pair, tmp_path):
    ref, _ = two_chain_pair
    out = tmp_path / "ca.pdb"
    tmscore._save_ca_pdb_with_ter(ref, str(out))
    r = subprocess.run([str(TMALIGN), str(out), str(out), "-ter", "0"],
                       capture_output=True, text=True)
    assert "Length of Chain_1:          60 residues" in r.stdout or \
           "Length of Chain_1: 60 residues" in " ".join(r.stdout.split()), r.stdout[:600]


@needs_binary
def test_tmscore_reflects_second_chain(two_chain_pair):
    ref, mob = two_chain_pair
    s = tmscore._run_tmalign_binary(mob, ref)
    assert s is not None
    # chain-A-only comparison would give 1.0; an assembly comparison must see chain B
    assert s < 0.9, s


@needs_binary
def test_identical_assembly_scores_one(two_chain_pair):
    ref, _ = two_chain_pair
    assert tmscore._run_tmalign_binary(ref, ref) == pytest.approx(1.0, abs=1e-3)


def test_fallback_applies_superposition(tmp_path):
    """C2: a rigidly rotated + translated copy must give TM ~ 1 in the fallback."""
    a = helix_ca(40)
    moved = rotate(a, 35.0, (0, 1, 1)) + np.array([7.0, -3.0, 2.0])
    seq = (SEQ_A + SEQ_B)[:40]
    p1 = write_ca_pdb(tmp_path / "a.pdb", {"A": (seq, a)})
    p2 = write_ca_pdb(tmp_path / "b.pdb", {"A": (seq, moved)})
    assert tmscore._tmscore_fallback(p1, p2) == pytest.approx(1.0, abs=1e-3)
