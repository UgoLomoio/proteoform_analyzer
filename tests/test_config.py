"""All presets in core/config.py instantiate and are internally consistent."""
from __future__ import annotations

import pytest

from proteoform_analyzer.core.config import PRESETS, AnalysisConfig
from proteoform_analyzer.core.pipeline import STEP_REGISTRY


def test_preset_count():
    # The CLI comment says "9 presets"; the dict actually holds 10.
    assert len(PRESETS) >= 9


@pytest.mark.parametrize("name", list(PRESETS))
def test_preset_instantiates(name):
    cfg = PRESETS[name]()
    assert isinstance(cfg, AnalysisConfig)
    assert cfg.uniprot_ids, name
    assert all(s in STEP_REGISTRY for s in cfg.steps), cfg.steps
    assert cfg.results_dir()


@pytest.mark.parametrize("name", list(PRESETS))
def test_preset_chain_map_matches_stoichiometry(name):
    cfg = PRESETS[name]()
    if not cfg.chain_map:
        pytest.skip("no explicit chain map")
    assert set(cfg.chain_map) == set(cfg.uniprot_ids)
    for uid, n in zip(cfg.uniprot_ids, cfg.subunit_stoichiometry or [cfg.n_subunits]):
        assert len(cfg.chain_map[uid]) == n, (uid, cfg.chain_map[uid], n)
    all_chains = [c for v in cfg.chain_map.values() for c in v]
    assert len(all_chains) == len(set(all_chains)) == cfg.total_chains


def test_default_steps_cover_registry():
    assert set(AnalysisConfig.default_steps()) == set(STEP_REGISTRY)
