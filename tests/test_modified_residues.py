"""Modified amino acids must not vanish from downstream analyses.

PTM-Psi writes a modified residue as an ATOM record under the non-standard
name "PTM". Three places kept only the 20 standard residue names and silently
deleted it: the MD cleaner, the docking receptor cleaner and the contact-network
reader. Every "PTM proteoform" analysed downstream was therefore a deletion
mutant (504 network nodes against 508 for the wild-type TTR tetramer).

All structures here are tiny synthetic peptides; no network, MD or docking
engine is needed.
"""
from __future__ import annotations

import numpy as np
import pytest

from conftest import has_module
from proteoform_analyzer.core.steps import _pdb_utils as pu

requires_bio = pytest.mark.skipif(not has_module("Bio"), reason="biopython not installed")


# ---------------------------------------------------------------------------
# synthetic structures
# ---------------------------------------------------------------------------
def _atom(serial, name, resname, chain, resseq, xyz, record="ATOM"):
    el = name.strip()[0] if name.strip()[0] in "CNOPS" else "F"
    return (f"{record:<6}{serial:5d} {name:<4} {resname:>3} {chain}{resseq:4d}    "
            f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00  0.00          {el:>2}\n")


def _peptide(resnames, chain="A", ptm_at=None, ptm_record="ATOM", extras=True):
    """Straight Calpha trace (3.8 A step). ``ptm_at`` is a 1-based index whose
    residue is written as the non-standard residue "PTM"."""
    lines, serial = [], 1
    for i, rn in enumerate(resnames, start=1):
        resname = "PTM" if i == ptm_at else rn
        rec = ptm_record if i == ptm_at else "ATOM"
        ca = np.array([3.8 * i, 0.0, 0.0])
        for name, off in (("N", (-1.2, 0.5, 0)), ("CA", (0, 0, 0)),
                          ("C", (1.2, 0.5, 0)), ("O", (1.2, 1.7, 0))):
            lines.append(_atom(serial, name, resname, chain, i, ca + off, rec))
            serial += 1
        if i == ptm_at and extras:
            for name, off in (("CB", (0, -1.5, 0)), ("OG1", (0, -2.5, 1.0)),
                              ("P", (0, -3.8, 1.5))):
                lines.append(_atom(serial, name, resname, chain, i, ca + off, rec))
                serial += 1
    return lines


def _ligands(start_serial=900):
    """A water and a heme-like HETATM: no N/CA/C backbone triplet."""
    out = [_atom(start_serial, "O", "HOH", "A", 201, (50, 50, 50), "HETATM")]
    for k, nm in enumerate(("FE", "NA", "NB", "CHA")):
        out.append(_atom(start_serial + 1 + k, nm, "HEM", "A", 301, (60 + k, 60, 60),
                         "HETATM"))
    return out


def _write(tmp_path, name, lines):
    p = tmp_path / name
    p.write_text("".join(lines) + "END\n")
    return str(p)


SEQ = ["GLY", "PRO", "THR", "GLY", "THR", "GLY", "GLU", "SER", "LYS", "CYS"]


@pytest.fixture
def wt(tmp_path):
    return _write(tmp_path, "wt.pdb", _peptide(SEQ))


@pytest.fixture
def ptm(tmp_path):
    return _write(tmp_path, "wt_phosphorylation_THR3.pdb",
                  _peptide(SEQ, ptm_at=3) + _ligands())


# ---------------------------------------------------------------------------
# detection
# ---------------------------------------------------------------------------
def test_modified_residue_detected_ligands_ignored(ptm, wt):
    assert pu.modified_residues(wt) == []
    assert pu.modified_residues(ptm) == [("A", 3, "", "PTM")]   # not HOH, not HEM


def test_modified_hetatm_residue_is_polymer(tmp_path):
    # e.g. TPO/SEP/MSE in an experimental structure: HETATM, but on the chain.
    p = _write(tmp_path, "tpo.pdb", _peptide(SEQ, ptm_at=5, ptm_record="HETATM"))
    assert pu.modified_residues(p) == [("A", 5, "", "PTM")]


# ---------------------------------------------------------------------------
# docking / MD cleaner
# ---------------------------------------------------------------------------
@requires_bio
def test_protein_select_keeps_modified_drops_ligands(ptm, tmp_path):
    from Bio.PDB import PDBParser, PDBIO
    s = PDBParser(QUIET=True).get_structure("x", ptm)
    out = tmp_path / "clean.pdb"
    io = PDBIO()
    io.set_structure(s)
    io.save(str(out), pu.protein_residue_select())
    names = {(r.get_resname(), r.id[1]) for r in PDBParser(QUIET=True)
             .get_structure("y", str(out)).get_residues()}
    assert ("PTM", 3) in names                       # modified residue survives
    assert not any(n in ("HOH", "HEM") for n, _ in names)
    assert len(names) == len(SEQ)                    # nothing else lost


@requires_bio
def test_docking_receptor_keeps_modified_residue(ptm, tmp_path):
    from proteoform_analyzer.core.steps import docking
    pdbqt = str(tmp_path / "rec.pdbqt")
    docking._pdb_to_pdbqt(ptm, pdbqt)               # cleaning runs before obabel
    clean = pdbqt + ".clean.pdb"
    assert pu.modified_residues(clean) == [("A", 3, "", "PTM")]
    txt = open(clean).read()
    assert "HOH" not in txt and "HEM" not in txt   # ligands/water still stripped


def test_md_skips_modified_residue_without_openmm(ptm, tmp_path):
    from proteoform_analyzer.core.steps import md
    r = md._run_openmm_single("ptm", ptm, None, str(tmp_path / "md"))
    assert r["rmsd_final"] is None
    assert "PTM3A" in r["skipped"]                  # names residue, number, chain
    assert "template" in r["skipped"]
    assert not (tmp_path / "md" / "ptm").exists()   # decided before any setup


def test_md_does_not_skip_unmodified(wt):
    from proteoform_analyzer.core.steps import md
    assert md._modified_residue_skip("wt", wt) is None


# ---------------------------------------------------------------------------
# relabelling for the contact network
# ---------------------------------------------------------------------------
def test_relabel_uses_wild_type_parent_residue(ptm, wt, tmp_path):
    dst = tmp_path / "relabelled.pdb"
    changed = pu.relabel_modified_residues(ptm, str(dst), reference=wt)
    assert changed == [("A", 3, "", "PTM", "THR")]    # parent from the WT file
    assert pu.modified_residues(str(dst)) == []
    # every other line is byte-identical
    a = open(ptm).read().splitlines()
    b = dst.read_text().splitlines()
    diff = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    assert all(" PTM A   3" in a[i] for i in diff) and diff


def test_relabel_placeholder_without_reference(ptm, tmp_path):
    dst = tmp_path / "relabelled.pdb"
    changed = pu.relabel_modified_residues(ptm, str(dst), reference=None)
    assert changed[0][4] == "ALA"


# ---------------------------------------------------------------------------
# contact network: node count must equal the wild type
# ---------------------------------------------------------------------------
@pytest.fixture
def pcn_miner():
    from proteoform_analyzer.core.steps import pcn
    try:
        return pcn, pcn._import_pcn()
    except Exception as exc:  # pragma: no cover - optional heavy deps
        pytest.skip(f"PCN-Miner not importable: {exc}")


def test_pcn_keeps_modified_residue_as_node(pcn_miner, wt, ptm, tmp_path):
    pcn, miner = pcn_miner
    G_wt, names_wt, _ = pcn._compute_pcn_graph(wt, miner, str(_mk(tmp_path / "a1")))
    G_ptm, names_ptm, _ = pcn._compute_pcn_graph(
        ptm, miner, str(_mk(tmp_path / "a2")), reference_pdb=wt)
    assert G_wt.number_of_nodes() == len(SEQ)
    assert G_ptm.number_of_nodes() == G_wt.number_of_nodes()         # was one fewer
    # node labels line up with the wild type (parent residue name, same number)
    assert [n for _, n in names_ptm] == [n for _, n in names_wt]


def _mk(path):
    path.mkdir(parents=True, exist_ok=True)
    return path
