"""Steps run in canonical dependency order whatever order the caller lists them.

Confirmed bug (interface audit #1): STEP_REGISTRY lists ``proteoform`` after
tmscore/pcn/md/esm2/docking/ddg and ``pocket`` after ``docking``; gui.py builds
custom-run step lists from that order, and run_analysis executed the list
verbatim, so every proteoform was missing from the steps that consume them.
"""
from __future__ import annotations

import os

import pytest

from conftest import requires_gradio
from proteoform_analyzer.core import pipeline
from proteoform_analyzer.core.config import AnalysisConfig
from proteoform_analyzer.core.pipeline import STEP_REGISTRY, StepResult

CANON = AnalysisConfig.default_steps()


def _assert_canonical(order):
    idx = [CANON.index(s) for s in order]
    assert idx == sorted(idx), order
    if "proteoform" in order:
        for consumer in ("tmscore", "pcn", "md", "esm2", "pocket", "docking", "ddg",
                         "impact_score"):
            if consumer in order:
                assert order.index("proteoform") < order.index(consumer)
    if "pocket" in order and "docking" in order:
        assert order.index("pocket") < order.index("docking")


@pytest.fixture
def recorder(monkeypatch):
    calls = []
    fake = {}
    for name, (desc, _fn) in STEP_REGISTRY.items():
        def _f(config, paths, _n=name):
            calls.append(_n)
            return StepResult(_n, "ok", "")
        fake[name] = (desc, _f)
    monkeypatch.setattr(pipeline, "STEP_REGISTRY", fake)
    return calls


@pytest.mark.parametrize("order", [
    list(STEP_REGISTRY),                 # registry order (what the GUI used)
    list(reversed(CANON)),               # fully reversed
    ["impact_score", "docking", "pocket", "tmscore", "proteoform"],
])
def test_run_analysis_executes_in_dependency_order(recorder, tmp_path, order):
    cfg = AnalysisConfig(uniprot_ids=["P02766"], steps=list(order),
                         work_dir=str(tmp_path))
    pipeline.run_analysis(cfg)
    assert sorted(recorder) == sorted(order)
    _assert_canonical(recorder)


def test_unknown_steps_still_reported(recorder, tmp_path):
    cfg = AnalysisConfig(uniprot_ids=["P02766"], steps=["ddg", "bogus", "sequence"],
                         work_dir=str(tmp_path))
    res = pipeline.run_analysis(cfg)
    assert recorder == ["sequence", "ddg"]
    assert any(r.step == "bogus" and r.status == "skipped" for r in res)


def test_partial_run_keeps_previous_results(recorder, tmp_path):
    """core audit M11: re-running a subset must not wipe the other steps' outputs."""
    cfg = AnalysisConfig(uniprot_ids=["P02766"], steps=["impact_score"],
                         work_dir=str(tmp_path))
    os.makedirs(os.path.join(cfg.results_dir(), "tmalign"), exist_ok=True)
    keep = os.path.join(cfg.results_dir(), "tmalign", "tm_scores_x.csv")
    open(keep, "w").write("Mutant,TM-score\n")
    pipeline.run_analysis(cfg)
    assert os.path.exists(keep)


@requires_gradio
def test_gui_build_config_emits_canonical_order():
    from proteoform_analyzer import gui
    cfg = gui._build_config(
        "P02766", 4, "4", "pairwise", 10, "V50M", 5, "boltz2", "", None,
        "openmm", 1000, "vina", "diffsbdd", "auto", False,
        list(STEP_REGISTRY), antibody_enabled=False)
    _assert_canonical(cfg.steps)
    assert set(cfg.steps) == set(STEP_REGISTRY)
