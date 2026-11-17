"""Residue mapping on the bundled inputs/ FASTA files.

Mature chains (UniProt numbering, 1-based inclusive):
  TTR P02766 21-147   HBA P69905 2-142   HBB P68871 2-147
"""
from __future__ import annotations

import pytest

from conftest import helix_ca, read_fasta, write_ca_pdb
from proteoform_analyzer.core.config import PRESETS
from proteoform_analyzer.core.steps import sequence as seqmod
from proteoform_analyzer.core.steps._resnum import map_site_to_structure

REGIONS = {"P02766": (21, 147), "P69905": (2, 142), "P68871": (2, 147)}
MATURE_START = {"P02766": "GPTGTGESK", "P69905": "VLSPADK", "P68871": "VHLTPEEK"}
# (uid, UniProt-numbered mutation, expected mature-numbered mutation)
CASES = [("P02766", "V50M", "V30M"),    # TTR V30M (familial amyloid polyneuropathy)
         ("P02766", "L75P", "L55P"),
         ("P68871", "E7V", "E6V"),      # HbS
         ("P68871", "E27K", "E26K"),    # HbE
         ("P69905", "V2A", "V1A")]


@pytest.mark.parametrize("uid", list(REGIONS))
def test_bundled_fasta_mature_region(uid):
    seq = read_fasta(uid)
    s, e = REGIONS[uid]
    assert len(seq) == e or len(seq) >= e
    mature = seqmod.mature_sequence(seq, (s, e))
    assert mature.startswith(MATURE_START[uid])
    assert len(mature) == e - s + 1


@pytest.mark.parametrize("uid,mut,mature_mut", CASES)
def test_uniprot_to_mature_numbering(uid, mut, mature_mut):
    seq = read_fasta(uid)
    pos = seqmod.parse_mutation_pos(mut)
    assert seq[pos - 1] == mut[0], "bundled FASTA disagrees with the UniProt WT residue"
    mpos = seqmod.to_mature_pos(REGIONS[uid], pos)
    assert f"{mut[0]}{mpos}{mut[-1]}" == mature_mut
    assert seqmod.mature_sequence(seq, REGIONS[uid])[mpos - 1] == mut[0]


def test_cleaved_sites_are_excluded():
    assert seqmod.to_mature_pos(REGIONS["P02766"], 10) is None          # signal peptide
    assert seqmod.is_cleaved_site(REGIONS["P69905"], 1)                  # initiator Met
    assert not seqmod.is_cleaved_site(REGIONS["P69905"], 2)


@pytest.mark.parametrize("preset", [n for n in PRESETS
                                    if set(PRESETS[n]().uniprot_ids) <= set(REGIONS)])
def test_presets_resolve_mature_sequences_offline(preset, make_paths):
    cfg = PRESETS[preset]()
    paths = make_paths(cfg)
    regions = seqmod.resolve_mature_regions(cfg, paths)
    for uid in cfg.uniprot_ids:
        assert regions[uid] == REGIONS[uid], (uid, regions[uid])
    mature = seqmod.get_mature_sequences(cfg, paths)
    for uid, m in zip(cfg.uniprot_ids, mature):
        assert m.startswith(MATURE_START[uid])


@pytest.mark.parametrize("uid,mut,mature_mut", CASES)
def test_map_site_onto_mature_numbered_structure(tmp_path, uid, mut, mature_mut):
    """A structure folded from the mature chain (author numbering 1..N) must
    resolve the mature-numbered site to the right residue."""
    from conftest import AA3
    mature = seqmod.mature_sequence(read_fasta(uid), REGIONS[uid])
    pdb = write_ca_pdb(tmp_path / "m.pdb", {"A": (mature, helix_ca(len(mature)))})
    mpos = int(mature_mut[1:-1])
    hit = map_site_to_structure(AA3[mut[0]], mpos, "A", pdb_path=pdb)
    assert hit is not None
    selector, ordinal = hit
    assert ordinal == mpos and selector == f"A:{AA3[mut[0]]}{mpos}"


def test_map_site_refuses_wrong_identity(tmp_path):
    mature = seqmod.mature_sequence(read_fasta("P02766"), REGIONS["P02766"])
    pdb = write_ca_pdb(tmp_path / "m.pdb", {"A": (mature, helix_ca(len(mature)))})
    # mature residue 30 is VAL; asking for TRP there must not be guessed
    assert map_site_to_structure("TRP", 30, "A", pdb_path=pdb) is None
