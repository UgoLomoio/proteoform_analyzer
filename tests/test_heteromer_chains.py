"""Heteromer chain mapping (core audit C5, C6).

C5: the folded assembly must carry the subunit->chain layout declared in
    config.chain_map (hemoglobin presets: A,C = HBA, B,D = HBB).
C6: ThermoMPNN must score one representative chain per subunit taken from
    chain_map, and accept each mutation only from its own subunit's run.
"""
from __future__ import annotations

import os

import pandas as pd
import pytest

from conftest import read_fasta
from proteoform_analyzer.core.config import PRESETS, hemoglobin_fast_config
from proteoform_analyzer.core.steps import boltz2_fold, ddg
from proteoform_analyzer.core.steps import sequence as seqmod


def _offline(cfg):
    cfg.mature_auto_detect = False
    cfg._sequences = [read_fasta(u) for u in cfg.uniprot_ids]
    return cfg


@pytest.mark.parametrize("name", list(PRESETS))
def test_fold_spec_uses_declared_chain_map(name):
    cfg = _offline(PRESETS[name]())
    if not cfg.chain_map:
        pytest.skip("no explicit chain map")
    mature = seqmod.get_mature_sequences(cfg)
    spec = boltz2_fold._build_yaml_spec(cfg, 0, "WT")
    by_id = {c["protein"]["id"]: c["protein"]["sequence"] for c in spec["sequences"]}
    for uid, seq in zip(cfg.uniprot_ids, mature):
        want = cfg.chain_map[uid][: (1 if cfg.is_monomer else None)]
        for cid in want:
            assert by_id.get(cid) == seq, (name, uid, cid)


def test_hemoglobin_mutation_lands_on_hbb_chains_only():
    cfg = _offline(hemoglobin_fast_config())
    spec = boltz2_fold._build_yaml_spec(cfg, 1, "E7V")       # HbS on HBB
    by_id = {c["protein"]["id"]: c["protein"]["sequence"] for c in spec["sequences"]}
    assert sorted(by_id) == ["A", "B", "C", "D"]
    for cid in cfg.chain_map["P68871"]:                      # B, D
        assert by_id[cid].startswith("VHLTPVEK"), cid         # mature E6V
    for cid in cfg.chain_map["P69905"]:                      # A, C
        assert by_id[cid].startswith("VLSPADK"), cid


# --------------------------------------------------------------------------
# C6
# --------------------------------------------------------------------------
def _fake_ssm_csv(seq: str, out_dir: str):
    """ThermoMPNN SSM output: every substitution at every position, 0-based."""
    rows = []
    for i, wt in enumerate(seq):
        for aa in "ACDEFGHIKLMNPQRSTVWY":
            if aa != wt:
                rows.append({"Model": "m", "Dataset": "d", "ddG_pred": 0.01 * i,
                             "position": i, "wildtype": wt, "mutation": aa})
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "ThermoMPNN_inference_x.csv"), index=False)


@pytest.mark.parametrize("chain_map", [
    {"P69905": ["A", "C"], "P68871": ["B", "D"]},   # hemoglobin presets
    {"P69905": ["B", "D"], "P68871": ["A", "C"]},   # swapped: chain_map must be honoured
])
def test_thermompnn_scores_each_subunit_once(make_paths, monkeypatch, chain_map):
    cfg = _offline(hemoglobin_fast_config())
    cfg.chain_map = chain_map
    cfg.run_ptm = False
    paths = make_paths(cfg)
    # HBA L3R (mature L2R) is HBA-only; HBB V2A (mature V1A) also matches HBA's
    # mature V1, i.e. it would be accepted from an alpha-chain run.
    cfg._mutation_lists = [["WT", "L3R"], ["WT", "V2A", "E7V"]]
    mature = dict(zip(cfg.uniprot_ids, seqmod.get_mature_sequences(cfg, paths)))
    chain_to_uid = {c: u for u, cs in chain_map.items() for c in cs}
    wt_pdb = os.path.join(paths["pdbs"], "wt-P69905-tetramer.pdb")
    open(wt_pdb, "w").write("END\n")

    seen_chains = []

    def fake_chain_run(script, ckpt, py, pdb, chain, out_dir):
        seen_chains.append(chain)
        d = os.path.join(out_dir, f"chain_{chain}")
        os.makedirs(d, exist_ok=True)
        _fake_ssm_csv(mature[chain_to_uid[chain]], d)
        return d

    monkeypatch.setattr(ddg, "_resolve_thermompnn", lambda c: ("s", "c", "py"))
    monkeypatch.setattr(ddg, "_thermompnn_for_chain_local", fake_chain_run)
    res = ddg.run_ddg(cfg, paths)
    assert res.status == "ok", res.message
    df = pd.read_csv(os.path.join(paths["ddg"], "ddg_summary.csv"))
    df = df[df["method"] == "thermompnn"]

    # one representative chain per subunit, both subunits covered
    assert sorted(chain_to_uid[c] for c in seen_chains) == ["P68871", "P69905"]
    # every requested mutation scored exactly once, attributed to its own subunit
    got = sorted(zip(df["uniprot_id"], df["mutation"]))
    assert got == sorted([("P69905", "L3R"), ("P68871", "V2A"), ("P68871", "E7V")]), got
