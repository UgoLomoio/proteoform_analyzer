"""GUI helpers and table wiring (interface audit #2-#4, #6, #16, #18-#20, #23, #32).

Nothing is launched; build_app() only constructs the Blocks object.
"""
from __future__ import annotations

import os
import time

import pandas as pd
import pytest

from conftest import requires_gradio

pytestmark = requires_gradio


@pytest.fixture(scope="module")
def gui():
    from proteoform_analyzer import gui as _gui
    return _gui


def _cfg(gui, mutations="E7V D95H|D75A", max_mut=5, uids="P69905,P68871", stoich="2,2"):
    return gui._build_config(uids, 4, stoich, "pairwise", 10, mutations, max_mut,
                             "boltz2", "", None, "openmm", 1000, "vina", "diffsbdd",
                             "auto", False, ["sequence", "structure"],
                             antibody_enabled=False)


def test_build_app_constructs_blocks(gui):
    import gradio as gr
    demo = gui.build_app()
    assert isinstance(demo, gr.Blocks)


def test_max_mutations_negative_means_no_cap(gui):
    """#6: -1 is the 'no cap' sentinel, not 'wild type only'."""
    cfg = _cfg(gui, max_mut=-1)
    assert cfg.max_mutations is None
    assert cfg.mutations == [["E7V", "D95H"], ["D75A"]]


def test_max_mutations_zero_means_wt_only(gui):
    cfg = _cfg(gui, max_mut=0)
    assert cfg.mutations == []


def test_max_mutations_does_not_drop_subunits(gui):
    """#16: slicing the per-subunit list by max_mutations dropped whole subunits."""
    cfg = _cfg(gui, max_mut=1)
    assert len(cfg.mutations) == 2


def test_find_wt_structure_never_returns_a_mutant(gui):
    """#3."""
    assert gui._find_wt_structure(["Mut_P02766_A65D-tetramer",
                                   "Mut_P02766_V50M-tetramer"]) is None
    assert gui._find_wt_structure(["Mut_x", "wt-P02766-tetramer"]) == "wt-P02766-tetramer"


@pytest.mark.xfail(reason="interface audit #32 DEFERRED: making _load_csv/"
                          "_df_to_table_fmt data-only requires adding explicit "
                          "headers= to every result gr.Dataframe (none set them "
                          "today); needs visual verification. See BUGFIXES.md.",
                   strict=True)
def test_load_csv_has_no_header_row(gui, tmp_path):
    """#32 (LOW, deferred)."""
    p = tmp_path / "t.csv"
    pd.DataFrame({"a": [1, 2], "b": [3, 4]}).to_csv(p, index=False)
    assert gui._load_csv(str(p)) == [[1, 3], [2, 4]]
    assert gui._df_to_table_fmt(pd.DataFrame({"a": [1.0]}), {"a": 2}) == [["1.00"]]


def test_find_csv_is_deterministic(gui, tmp_path, monkeypatch):
    """#19: shallowest / shortest match wins, independent of os.walk order.
    os.walk is replaced by one that lists entries in reverse order, which is
    a legal filesystem order."""
    deep = tmp_path / "z" / "ensemble"
    deep.mkdir(parents=True)
    (deep / "docking_summary.csv").write_text("x\n")
    (tmp_path / "docking_summary_boltz2.csv").write_text("x\n")
    (tmp_path / "docking_summary.csv").write_text("x\n")
    real_walk = os.walk

    def reversed_walk(top, *a, **k):
        for root, dirs, files in real_walk(top, *a, **k):
            dirs.sort(reverse=True)
            yield root, dirs, sorted(files, reverse=True)
    monkeypatch.setattr(os, "walk", reversed_walk)
    assert gui._find_csv(str(tmp_path), "docking_summary") == \
        os.path.join(str(tmp_path), "docking_summary.csv")


def test_community_file_fallback_and_recency(gui, tmp_path):
    """#20: fallback search runs even when the canonical dir exists; most recent wins."""
    pcn = tmp_path / "pcn"
    canon = pcn / "Communities" / "louvainlouvain" / "Communities"
    canon.mkdir(parents=True)
    other = pcn / "Communities" / "elsewhere"
    other.mkdir(parents=True)
    f = other / "S1_Communities_louvain_ncoms7.txt"
    f.write_text("x")
    assert gui._find_community_file(str(pcn), "louvain", "S1") == str(f)
    old = canon / "S2_Communities_louvain_ncoms10.txt"
    new = canon / "S2_Communities_louvain_ncoms2.txt"
    old.write_text("x"); new.write_text("x")
    t = time.time()
    os.utime(old, (t - 100, t - 100)); os.utime(new, (t, t))
    assert gui._find_community_file(str(pcn), "louvain", "S2") == str(new)


@pytest.fixture
def results_dir(tmp_path):
    rd = tmp_path / "rd"
    (rd / "pockets").mkdir(parents=True)
    pd.DataFrame({"structure": ["Mut_A"], "method": ["p2rank"], "center_x": [1.0],
                  "center_y": [2.0], "center_z": [3.0], "box_size": [24.0],
                  "volume": [512.5], "score": [0.75], "volume_method": ["fpocket"],
                  "detector_failed": [False]}).to_csv(rd / "pockets" / "pocket_predictions.csv",
                                                      index=False)
    pd.DataFrame({"proteoform": ["Mut_A"], "volume_change": [12.0],
                  "center_displacement_A": [1.5], "wt_volume": [500.5],
                  "mut_volume": [512.5]}).to_csv(rd / "pockets" / "pocket_drift.csv", index=False)
    pd.DataFrame({"uniprot_id": ["P02766"], "mature_start": [21], "mature_end": [147],
                  "n_cleaved_region": [2], "cleaved_mutations": ["M1T;A9T"]}
                 ).to_csv(rd / "mature_chain_report.csv", index=False)
    return str(rd)


def test_results_tables_align_with_headers(gui, results_dir):
    """#2 / #18: positional gr.Dataframe headers must line up with the values."""
    out = gui.refresh_all_results({"results_dir": results_dir})
    pocket_rows, drift_rows = out[11], out[12]
    pocket_headers = ["structure", "method", "center_x", "center_y", "center_z",
                      "volume", "score"]
    row = dict(zip(pocket_headers, pocket_rows[-1]))
    assert float(row["volume"]) == pytest.approx(512.5)
    assert float(row["score"]) == pytest.approx(0.75)
    drift_headers = ["proteoform", "volume_change", "center_displacement_A",
                     "wt_volume", "mut_volume"]
    row = dict(zip(drift_headers, drift_rows[-1]))
    assert float(row["wt_volume"]) == pytest.approx(500.5)
    assert float(row["center_displacement_A"]) == pytest.approx(1.5)


def test_cleaved_mutation_warning_is_shown(gui, results_dir):
    """#4: `pd` shadowing made this banner raise and get swallowed."""
    out = gui.refresh_all_results({"results_dir": results_dir})
    warn = out[2]
    assert warn.get("visible") is True
    assert "2 mutation(s)" in warn.get("value", "")


def test_pocket_volume_plot_not_built_from_drift(gui, tmp_path):
    """#23: with no pocket_predictions.csv the pocket-volume plot must be empty,
    not drawn from pocket_drift.csv."""
    rd = tmp_path / "rd2"
    (rd / "pockets").mkdir(parents=True)
    pd.DataFrame({"proteoform": ["Mut_A"], "volume_change": [12.0],
                  "center_displacement_A": [1.5], "wt_volume": [500.5],
                  "mut_volume": [512.5]}).to_csv(rd / "pockets" / "pocket_drift.csv", index=False)
    panels = gui._build_result_plots(str(rd))
    assert "pocket_vol" not in panels.get("_populated", set())
