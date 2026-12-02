"""Proteoform Impact Score on synthetic panels (core audit C3, C4, + N1).

Panel: WT reference + four mutants M1..M4 of TTR.
  * TM-score      : all four measured, all different            -> informative
  * docking       : M1, M2 measured with the SAME |shift| (1.0);
                    M3, M4 have NO row (failed receptor prep)
  * MD            : M1, M2 measured; M3 row with empty rmsd_final (crashed
                    trajectory); M4 has no row at all
"""
from __future__ import annotations

import math
import os
import sys
import types

import numpy as np
import pandas as pd
import pytest

from proteoform_analyzer.core.config import AnalysisConfig, ttr_fast_config
from proteoform_analyzer.core.steps import impact_score

TAG = "tetramer"
WT = f"wt-P02766-{TAG}"
M = {k: f"Mut_P02766_{m}-{TAG}" for k, m in
     {"M1": "V50M", "M2": "T80A", "M3": "A65D", "M4": "F53L"}.items()}


def _write(paths, engine="vina"):
    pd.DataFrame({"Mutant": [WT, M["M1"], M["M2"], M["M3"], M["M4"]],
                  "TM-score": [1.0, 0.95, 0.90, 0.97, 0.92]}
                 ).to_csv(os.path.join(paths["tmalign"], "tm_scores_P02766.csv"), index=False)
    d = os.path.join(paths["docking"], engine)
    os.makedirs(d, exist_ok=True)
    pd.DataFrame({"structure": [WT, M["M1"], M["M2"]],
                  "affinity_kcal_mol": [-5.0, -4.0, -6.0]}
                 ).to_csv(os.path.join(d, "docking_summary.csv"), index=False)
    pd.DataFrame({"name": [WT, M["M1"], M["M2"], M["M3"]],
                  "rmsd_final": [1.0, 2.0, 3.0, None]}
                 ).to_csv(os.path.join(paths["molecular_dynamics"], "md_summary.csv"), index=False)


@pytest.fixture
def scored(make_paths):
    cfg = AnalysisConfig(uniprot_ids=["P02766"], n_subunits=4,
                         subunit_stoichiometry=[4], steps=["impact_score"])
    paths = make_paths(cfg)
    _write(paths, cfg.docking_engine)
    res = impact_score.run_impact_score(cfg, paths)
    assert res.status == "ok", res.message
    out = paths["impact"]
    df = pd.read_csv(os.path.join(out, "proteoform_impact_scores.csv")).set_index("proteoform")
    meta = pd.read_csv(os.path.join(out, "impact_score_components.csv")).set_index("component")
    return df, meta


def test_failed_md_member_not_given_best_dynamics(scored):
    df, _ = scored
    measured = df.loc[[M["M1"], M["M2"]], "dynamics"].astype(float)
    for k in ("M3", "M4"):
        v = df.loc[M[k], "dynamics"]
        assert pd.isna(v) or float(v) > measured.min(), (k, v)


def test_failed_docking_member_not_given_best_binding(scored):
    df, _ = scored
    for k in ("M3", "M4"):
        v = df.loc[M[k], "binding"] if "binding" in df.columns else float("nan")
        assert pd.isna(v) or float(v) > 0.0, (k, v)


def test_missing_data_does_not_make_component_informative(scored):
    """binding is constant (1.0) over the members that HAVE it; the missing
    members must not create the spread that passes the active-set test."""
    _, meta = scored
    assert not bool(meta.loc["binding", "used"])
    assert bool(meta.loc["structural", "used"])
    assert bool(meta.loc["dynamics", "used"])


def test_composite_renormalised_over_measured_components(scored):
    df, meta = scored
    # M4: only `structural` is measured among the used components, so its
    # composite must equal its structural value (weights renormalised per row).
    assert math.isclose(float(df.loc[M["M4"], "composite"]),
                        float(df.loc[M["M4"], "structural"]), rel_tol=1e-9)
    assert "n_components_used" in df.columns
    assert int(df.loc[M["M4"], "n_components_used"]) == 1
    assert int(df.loc[M["M1"], "n_components_used"]) == 2
    assert {"n_measured", "n_missing"} <= set(meta.columns)


# --------------------------------------------------------------------------
# C3: the sequence component must join to the proteoforms
# --------------------------------------------------------------------------
def test_sequence_component_joins_to_proteoforms(make_paths, monkeypatch):
    """Run the real esm2 step (with a stub embedder) and then impact_score."""
    from proteoform_analyzer.core.steps import esm2

    cfg = ttr_fast_config()
    cfg.steps = ["esm2", "impact_score"]
    paths = make_paths(cfg)
    muts = ["WT", "V50M", "T80A", "A65D"]
    from conftest import read_fasta
    cfg._sequences = [read_fasta("P02766")]
    cfg._mutation_lists = [muts]

    vecs = {0: [0.0, 0.0], 1: [1.0, 0.0], 2: [0.0, 2.0], 3: [3.0, 0.0]}
    monkeypatch.setitem(sys.modules, "esm", types.ModuleType("esm"))
    monkeypatch.setattr(esm2, "_embed_sequences",
                        lambda seqs, model_name=None: np.array([vecs[i] for i in range(len(seqs))]))
    r = esm2.run_esm2(cfg, paths)
    assert os.path.exists(os.path.join(paths["embeddings"], "embedding_labels.csv")), r.message

    pd.DataFrame({"Mutant": [WT] + [f"Mut_P02766_{m}-{TAG}" for m in muts[1:]],
                  "TM-score": [1.0, 0.99, 0.98, 0.97]}
                 ).to_csv(os.path.join(paths["tmalign"], "tm_scores_P02766.csv"), index=False)
    res = impact_score.run_impact_score(cfg, paths)
    assert res.status == "ok", res.message
    df = pd.read_csv(os.path.join(paths["impact"], "proteoform_impact_scores.csv")).set_index("proteoform")
    seq = df["sequence"].astype(float)
    assert seq.notna().all() and (seq > 0).all(), seq.to_dict()
    # distances 1, 2, 3 normalised by 3
    assert math.isclose(seq[f"Mut_P02766_A65D-{TAG}"], 1.0)
    assert math.isclose(seq[f"Mut_P02766_V50M-{TAG}"], 1.0 / 3.0)
    meta = pd.read_csv(os.path.join(paths["impact"], "impact_score_components.csv")).set_index("component")
    assert bool(meta.loc["sequence", "used"])


def test_sequence_distance_uses_own_subunit_wt(make_paths):
    """N1 (new, exposed once C3 is fixed): in a heteromer each mutant's ESM2
    distance must be measured from ITS OWN subunit's WT embedding, not from
    the first subunit's WT (HBB vs HBA WT is dominated by the subunit identity)."""
    cfg = AnalysisConfig(uniprot_ids=["P69905", "P68871"], n_subunits=4,
                         subunit_stoichiometry=[2, 2], steps=["impact_score"])
    paths = make_paths(cfg)
    emb = np.array([[0.0, 0.0], [1.0, 0.0], [10.0, 0.0], [10.5, 0.0]])
    np.save(os.path.join(paths["embeddings"], "embeddings.npy"), emb)
    hba, hbb = f"Mut_P69905_L3R-{TAG}", f"Mut_P68871_E7V-{TAG}"
    pd.DataFrame({"label": ["WT", "L3R", "WT", "E7V"],
                  "structure": [f"wt-P69905-{TAG}", hba, f"wt-P69905-{TAG}", hbb],
                  "subunit": ["P69905", "P69905", "P68871", "P68871"]}
                 ).to_csv(os.path.join(paths["embeddings"], "embedding_labels.csv"), index=False)
    pd.DataFrame({"Mutant": [f"wt-P69905-{TAG}", hba, hbb], "TM-score": [1.0, 0.99, 0.98]}
                 ).to_csv(os.path.join(paths["tmalign"], "tm_scores_x.csv"), index=False)
    res = impact_score.run_impact_score(cfg, paths)
    assert res.status == "ok", res.message
    df = pd.read_csv(os.path.join(paths["impact"], "proteoform_impact_scores.csv")).set_index("proteoform")
    assert math.isclose(float(df.loc[hba, "sequence"]), 1.0)
    assert math.isclose(float(df.loc[hbb, "sequence"]), 0.5)
