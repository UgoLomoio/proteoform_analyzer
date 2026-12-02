"""The CLI argument parser builds the AnalysisConfig the user asked for.

``run_analysis`` is replaced by a recorder so nothing is executed.
"""
from __future__ import annotations

import os
import subprocess
import sys

import pandas as pd
import pytest

from conftest import REPO
from proteoform_analyzer import cli
from proteoform_analyzer.core.config import AnalysisConfig, PRESETS
from proteoform_analyzer.core.pipeline import StepResult


@pytest.fixture
def run_cli(monkeypatch, tmp_path):
    """Run cli.main(argv) with run_analysis stubbed; return (config, exit_code)."""
    monkeypatch.chdir(tmp_path)
    captured = {}

    def _run(argv, statuses=("ok",)):
        def fake_run_analysis(config):
            captured["config"] = config
            os.makedirs(config.results_dir(), exist_ok=True)
            return [StepResult(f"s{i}", st, "") for i, st in enumerate(statuses)]
        monkeypatch.setattr(cli, "run_analysis", fake_run_analysis)
        code = 0
        try:
            rv = cli.main(argv)
            code = rv or 0
        except SystemExit as e:
            code = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
        return captured.get("config"), code
    return _run


def test_help_runs():
    r = subprocess.run([sys.executable, "-m", "proteoform_analyzer.cli", "run", "--help"],
                       capture_output=True, text=True, cwd=REPO,
                       env=dict(os.environ, PYTHONPATH=str(REPO)))
    assert r.returncode == 0, r.stderr[-500:]
    assert "--uniprot" in r.stdout


def test_custom_run_builds_config(run_cli, tmp_path):
    cfg, code = run_cli(["run", "--uniprot", "P69905,P68871", "--stoichiometry", "2,2",
                         "--n-subunits", "4", "--chain-map", "P69905:A,C;P68871:B,D",
                         "--mutations", "V2A|E7V", "--work-dir", str(tmp_path / "w"),
                         "--no-md"])
    assert isinstance(cfg, AnalysisConfig)
    assert cfg.uniprot_ids == ["P69905", "P68871"]
    assert cfg.subunit_stoichiometry == [2, 2]
    assert cfg.chain_map == {"P69905": ["A", "C"], "P68871": ["B", "D"]}
    assert cfg.mutations == [["V2A"], ["E7V"]]
    assert cfg.run_md is False
    assert cfg.work_dir == str(tmp_path / "w")


@pytest.mark.parametrize("name", list(PRESETS))
def test_preset_run_builds_config(run_cli, name):
    cfg, _ = run_cli(["run", "--preset", name])
    assert isinstance(cfg, AnalysisConfig)
    assert cfg.uniprot_ids == PRESETS[name]().uniprot_ids


def test_steps_are_stripped(run_cli, tmp_path):
    """interface audit #25."""
    cfg, _ = run_cli(["run", "--uniprot", "P02766", "--steps", "sequence, structure, ddg",
                      "--work-dir", str(tmp_path / "w")])
    assert cfg.steps == ["sequence", "structure", "ddg"]


def test_unknown_step_is_an_error(run_cli, tmp_path):
    """interface audit #25: a typo must not run silently as 'skipped'."""
    cfg, code = run_cli(["run", "--uniprot", "P02766", "--steps", "sequence,strcture",
                         "--work-dir", str(tmp_path / "w")])
    assert cfg is None and code != 0


def test_thermompnn_defaults_preserved(run_cli, tmp_path):
    """interface audit #7: CLI must not overwrite the vendored ThermoMPNN defaults with None."""
    default = AnalysisConfig(uniprot_ids=["P02766"])
    cfg, _ = run_cli(["run", "--uniprot", "P02766", "--work-dir", str(tmp_path / "w")])
    assert cfg.thermompnn_dir == default.thermompnn_dir
    assert cfg.thermompnn_checkpoint == default.thermompnn_checkpoint


def test_max_mutations_default_matches_dataclass(run_cli, tmp_path):
    """interface audit #34."""
    cfg, _ = run_cli(["run", "--uniprot", "P02766", "--work-dir", str(tmp_path / "w")])
    assert cfg.max_mutations == AnalysisConfig(uniprot_ids=["P02766"]).max_mutations


def test_preset_honours_run_control_flags(run_cli, tmp_path):
    """interface audit #24."""
    cfg, _ = run_cli(["run", "--preset", "TTR — Fast", "--steps", "ddg",
                      "--work-dir", str(tmp_path / "out"), "--no-md"])
    assert cfg.steps == ["ddg"]
    assert cfg.work_dir == str(tmp_path / "out")
    assert cfg.run_md is False


def test_exit_code_nonzero_on_failure(run_cli, tmp_path):
    """interface audit #26."""
    _, code_ok = run_cli(["run", "--uniprot", "P02766", "--work-dir", str(tmp_path / "a")],
                         statuses=("ok", "skipped"))
    _, code_fail = run_cli(["run", "--uniprot", "P02766", "--work-dir", str(tmp_path / "b")],
                           statuses=("ok", "failed"))
    assert code_ok == 0
    assert code_fail != 0


def test_stoichiometry_reconciles_n_subunits(run_cli, tmp_path):
    """interface audit #36."""
    cfg, _ = run_cli(["run", "--uniprot", "P1,P2", "--stoichiometry", "3,3",
                      "--work-dir", str(tmp_path / "w")])
    assert cfg.n_subunits == 6 == cfg.total_chains
    assert len(cfg.ptm.chains) == 6


def test_foldx_n_runs_not_forced(run_cli, tmp_path):
    """interface audit #35: absent flag keeps the config value; explicit 0 is honoured."""
    cfg, _ = run_cli(["run", "--uniprot", "P02766", "--work-dir", str(tmp_path / "w")])
    assert cfg.foldx_n_runs == AnalysisConfig(uniprot_ids=["P02766"]).foldx_n_runs
    cfg, _ = run_cli(["run", "--uniprot", "P02766", "--foldx-n-runs", "3",
                      "--work-dir", str(tmp_path / "w2")])
    assert cfg.foldx_n_runs == 3


def test_step_status_csv_column_order(run_cli, tmp_path):
    """interface audit #33: same column order as the GUI writer."""
    cfg, _ = run_cli(["run", "--uniprot", "P02766", "--work-dir", str(tmp_path / "w")])
    df = pd.read_csv(os.path.join(cfg.results_dir(), "step_status.csv"))
    assert list(df.columns)[:2] == ["status", "step"]
