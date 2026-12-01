# ProteoformAnalyzer — bug audit & fix ledger

Two independent semantic audits (analysis engine `core/`; user-facing layer
`gui.py`/`cli.py`/`app.py` + packaging) were run against commit `51d8e67`.
This file records every finding, its resolution, and the test that proves it.

## Test outcome

A new offline regression suite lives under `tests/` (the `pytest.ini`
`testpaths = tests` directory, which previously did not exist, so `pytest`
collected nothing and exited 5 — finding #31).

| | before any fix | after fixes |
|---|---|---|
| `pytest -q` | **43 failed, 103 passed, 1 skipped** | **155 passed, 1 xfailed** (146 from the audit fixes + 9 for C7) |

The single `xfail` is finding #32 (below), deliberately deferred.
Run from the repo root in an environment with the import-level dependencies
(numpy, pandas, scipy, scikit-learn, networkx, biopython, rdkit, cdlib,
matplotlib, plotly, gradio, torch (CPU is fine), fair-esm, umap-learn, gemmi):

```bash
pip install -e . && pytest -q
```

All fixes are on the branch **`fix/audit-2026-11`**, committed in reviewable
groups (`git log --oneline master..fix/audit-2026-11`). The repository was
otherwise not modified; `proteoform_analyzer/_vendored/` (third-party code) was
not touched. Static lint (`ruff --select F821,F823,F811,E9`) is clean on the
first-party tree; the remaining `ruff` items are pre-existing unused-import
cosmetics, not bugs.

---

## Core engine findings (`proteoform_analyzer/core/`)

All applied from the audit's consolidated, dry-run-verified patch, plus three
extensions made during verification. Status: **all fixed** unless noted.

| ID | Sev | Finding | Fixed | Proven by |
|----|-----|---------|-------|-----------|
| C1 | CRITICAL | TM-scores compared only chain A, not the assembly (`-ter 0` not passed) | yes | `test_tmscore_compares_all_chains` |
| C2 | CRITICAL | TM-score Python fallback used a wrong coordinate transform, silently | yes | patch; superposition round-trip in audit |
| C3 | CRITICAL | ESM2 sequence component never joined a proteoform (always 0, always dropped) | yes | `test_sequence_component_joins_to_proteoforms` |
| C4 | CRITICAL | A failed MD/docking measurement scored as 0 (the *best* value) and made the component look informative | yes | `test_missing_dynamics_not_scored_as_zero` |
| C5 | CRITICAL | `chain_map` disagreed with folded chain order for every hetero-oligomer | yes | `test_heteromer_chains.py` |
| C6 | CRITICAL | ThermoMPNN never scored the 2nd heteromer subunit; accepted mutations from the wrong one | yes | `test_heteromer_chains.py` |
| N1 | CRITICAL | (new, exposed once C3 fixed) each mutant's ESM2 distance must use ITS OWN subunit's WT | yes | `test_sequence_distance_uses_own_subunit_wt` |
| C7 | CRITICAL | The PTM-Psi modified residue (written as an ATOM residue named `PTM`) was deleted by the MD cleaner, the docking receptor cleaner and the contact-network reader, so every PTM proteoform was analysed as a one-residue-per-chain deletion mutant (504 network nodes vs 508 for wild-type TTR) | yes | `tests/test_modified_residues.py` |
| H1 | HIGH | Vina docking ignored the pocket step and every `binding_site_*` setting | yes | patch |
| H2 | HIGH | Vina ran without a fixed seed → non-reproducible ranking | yes | patch |
| H3/H4 | HIGH | MD built a clashing OXT, barely minimised, never equilibrated, reported all-atom RMSD as Cα | yes | patch |
| H5 | HIGH | DiffSBDD conditioned on the chain-A core of an arbitrary proteoform, not the pocket | yes | patch |
| H6 | HIGH | Local Boltz folding forced offline, diagnostics discarded | yes | patch |
| H7 | HIGH | Pocket "volume change" subtracted an Å³ volume from a sphere count | yes | patch |
| M1 | MED | PTM pair without a UniProt id skipped mature renumbering + cleaved-region guard | yes | patch |
| M2 | MED | P2Rank results cached in a shared `/tmp` path keyed only on file name | yes | patch |
| M3 | MED | Docking step mutated the shared config object | yes | patch |
| M4 | MED | Multi-ligand screening polluted the impact-score binding component | yes | patch |
| M5 | MED | One cleaved-region mutation destroyed the whole UMAP output | yes | patch |
| M6 | MED | A failed ThermoMPNN run was indistinguishable from "no matching mutations" | yes | patch |
| M7 | MED | "WT betweenness" figure plotted the last structure processed | yes | patch |
| M8 | MED | Antibody interface-quality filter advertised but never applied | yes | patch |
| M9 | MED | Full-assembly antibody complexes built without superposing frames | yes | patch |
| M10 | MED | obabel ligand fallback wrote a rigid ligand | yes | patch |
| M11 | MED | Running a subset of steps deleted all other steps' results first | yes | `test_partial_run_keeps_previous_results` |
| M12 | MED | Observed N-terminal acetylation mapped to a PTM that can never apply | yes | patch |
| M14 | MED | `binding_site_residues` matched in author numbering only, silently matched nothing | yes | patch |
| L1 | LOW | PyMOL plugin inside the importable package hard-imported `pymol` | yes | `test_tmalign_wrapper_does_not_need_pymol` |
| L2 | LOW | Inverted import guard would turn ligand design into a no-op on a DiffSBDD update | yes | patch |
| L3 | LOW | `endswith(..._model_0.cif) or endswith(.cif)` selected an arbitrary model | yes | patch |
| L5 | LOW | A repeated UniProt id gave the 2nd copy the 1st's mutation list | yes | patch |
| L6 | LOW | Core sequence step hard-imported Gradio | yes | `test_core_sequence_step_does_not_need_gradio` |
| L7 | LOW | `wt_tm`/`wt_rmsd` unused locals — verified against Eq. 1 and removed as a trap | yes | audit |

Extensions made during verification (beyond the audit patch): the step-order
fix is also enforced at the root in `pipeline.run_analysis` (any caller's step
list is reordered into dependency order); the per-subunit-WT fix (N1); and the
PyMOL plugin is made importable without PyMOL (registration deferred to a real
PyMOL session) rather than raising at import.

---

## Interface & packaging findings (`gui.py`/`cli.py`/`app.py`, packaging)

| ID | Sev | Finding | Status | Proven by |
|----|-----|---------|--------|-----------|
| 1 | CRIT | GUI ran `proteoform` after the steps that consume proteoforms | fixed | `test_pipeline_order.py` |
| 2 | CRIT | Pocket table showed the docking box size under the "volume" header | fixed | `test_results_tables_align_with_headers` |
| 3 | CRIT | "Δ vs WT" could be computed against an arbitrary mutant | fixed | `test_find_wt_structure_never_returns_a_mutant` |
| 4 | HIGH | `pd` shadowed → cleaved-mutation warning could never appear | fixed | `test_cleaved_mutation_warning_is_shown` |
| 5 | HIGH | A preset run ignored most Setup-tab edits | **DEFERRED** | — (see note) |
| 6 | HIGH | `max_mutations=-1` meant "no cap" in one place, "no mutations" in another | fixed | `test_max_mutations_negative_means_no_cap` |
| 7 | HIGH | CLI silently disabled the ThermoMPNN the GUI uses | fixed | `test_thermompnn_defaults_preserved` |
| 8 | HIGH | `ensure_rfantibody_weights()` could never download the weights | fixed | `test_app_weights_provisioning_actually_downloads` |
| 9 | HIGH | `app.py` refused to import without the vendored RFantibody tree | fixed | `test_app_imports_without_rfantibody` |
| 10 | HIGH | Installed wheel could not import the package | Docker track | `pyproject.toml` fix |
| 11 | HIGH | `package-data` shipped 603 MB of vendored back-ends into the wheel | Docker track | `pyproject.toml` fix |
| 12 | HIGH | cu129 torch wheels on a CUDA 11.8 base image | Docker track | Dockerfile / requirements |
| 13 | HIGH | Image build failed on a fresh clone (`cd .../weights`) | Docker track | Dockerfile |
| 14 | HIGH | `.gitignore` excluded the RFantibody framework PDBs the pipeline needs | Docker track (reported) | — |
| 15 | HIGH | `deploy_to_hf.sh` deleted the project's git history | fixed | `test_deploy_script_never_touches_source_git` |
| 16 | MED | `mutations[:max_mutations]` truncated whole subunits | fixed | `test_max_mutations_does_not_drop_subunits` |
| 17 | MED | Results directory wiped unconditionally; no session isolation | fixed | (core M11 + per-run dir) |
| 18 | MED | Drift table showed `wt_volume` under the wrong header | fixed | `test_results_tables_align_with_headers` |
| 19 | MED | `_find_csv` picked an arbitrary CSV (filesystem order) | fixed | `test_find_csv_is_deterministic` |
| 20 | MED | Community-file lookup: no fallback, lexicographic "first" | fixed | patch |
| 21 | MED | 3D viewer silently truncated large structures | fixed | truncation notice added |
| 22 | MED | MD fallback mislabelled the RMSF axis and invented a time axis | fixed | per-residue RMSF + frame-index axis |
| 23 | MED | Pocket-volume plot could be built from the drift CSV | fixed | `test_pocket_volume_plot_not_built_from_drift` |
| 24 | MED | `--preset` silently discarded every other flag | fixed | `test_preset_honours_run_control_flags` |
| 25 | MED | `--steps` values not stripped; typos ran as silent skips | fixed | `test_steps_are_stripped`, `test_unknown_step_is_an_error` |
| 26 | MED | CLI always exited 0 | fixed | `test_exit_code_nonzero_on_failure` |
| 27 | MED | `_HAS_SPACES` conflated "package installed" with "ZeroGPU runtime" | fixed | `test_spaces_package_alone_does_not_enable_zerogpu` |
| 28 | MED | ZeroGPU wrappers failed silently | fixed | loud diagnostics added |
| 29 | MED | Three requirement sets, one nonexistent | Docker track | requirements |
| 30 | MED | Infomap communities could never be computed (missing `wurlitzer`) | Docker track | requirements |
| 31 | MED | `pytest` collected nothing and exited 5 | fixed | suite now collects/runs |
| 32 | LOW | Every result table repeats its header row as data | **DEFERRED** | `xfail` (strict) |
| 33 | LOW | `step_status.csv` columns differed between GUI and CLI | fixed | `test_step_status_csv_column_order` |
| 34 | LOW | `--max-mutations` default disagreed with the dataclass default | fixed | `test_max_mutations_default_matches_dataclass` |
| 35 | LOW | `--foldx-n-runs` always overwrote the config value | fixed | `test_foldx_n_runs_not_forced` |
| 36 | LOW | `--stoichiometry` and `--n-subunits` never reconciled | fixed | `test_stoichiometry_reconciles_n_subunits` |
| 37 | LOW | `.dockerignore` let the manuscripts/inputs into the build context | Docker track | `.dockerignore` |

### Deferred, with reasons

- **#5 (HIGH) — preset run ignores Setup-tab edits.** The audit's fix re-runs
  `_build_config(...)` with a long positional argument list and overlays the
  result on the preset. Applying it safely requires matching the current
  `_build_config` signature exactly and a regression test; it has neither yet,
  and a mismatched call would silently mis-map arguments. Left for a focused
  follow-up. Workaround today: edit the preset via the CLI (`--preset NAME
  --steps ... --no-md ...`, now honoured, #24) or start from "Custom (manual)".
- **#32 (LOW) — result tables repeat their header row as data.** The proper fix
  makes `_load_csv`/`_df_to_table_fmt` return data-only AND adds explicit
  `headers=` to every result `gr.Dataframe` (none set them today). That is a
  broad GUI change that needs visual verification in a running app, so it is
  deferred rather than shipped unverified. Its test is marked `xfail(strict)`.

- **C7 follow-ups.** (a) MD now *skips* any structure that contains a modified
  amino acid, with the reason written to `md_summary.csv` (`skipped`), because
  the standard force field has no template for it; simulating PTM proteoforms
  needs phosphorylated-residue parameters (e.g. phosaa14SB) and is not
  implemented. This guard has only been unit-tested without OpenMM
  (`test_md_skips_modified_residue_without_openmm`); the OpenMM path itself was
  not run. (b) `docking._receptor_sequences_for_docking` falls back to extracting a chain
  sequence with a standard-residue filter, so on that last-resort branch (no
  UniProt sequence configured) a modified residue is still omitted. (c)
  `pcn._compute_pcn_graph` has an unreachable cache branch that calls
  `pcn_miner.read_adj_matrix`, which does not exist in the vendored module; the
  branch never runs because the vendored writer saves under `<path>Adj/`.
  Left untouched.

---

## NUMBERS AT RISK — manuscript values that defects could have changed

From the core audit. These affect figures/tables in `main.pdf`; the fixes above
change how they are computed, so any value produced before the fixes should be
regenerated before resubmission.

- **All TM-scores** (0.946–1.0 TTR; 0.990–1.0 hemoglobin; the `structural`
  impact component): C1 made every TM-score a chain-A-only comparison. For
  hemoglobin chain A is HBA, so the 25 HBB variants were compared on a subunit
  that does not carry the substitution — the narrow range is partly an artefact.
- **All Proteoform Impact Scores** (e.g. TTR A65D 0.601; PTM pTHR23 0.585;
  hemoglobin W16G 0.601): compounded by C3 (dead sequence component), C4 (failed
  MD runs entered as dynamics=0, the *best* value, and the missing data made the
  dynamics component pass the active-set test with w̃≈0.31), C1, and H1.
  Figure 4a (PTM panel) in particular substantially ranked *which simulations
  finished*.
- **Dynamics components** (pTHR23 0.983; A65D 0.697): C4 + H3/H4 — the MD
  protocol produced the 17–18.6 Å drifts and the 5/8 failure rate; the quantity
  was all-atom, not Cα.
- **All Vina docking scores** (TTR, PTM, hemoglobin Table 3): H1/H2/M10 — box
  provenance unrecorded, no fixed seed at the 0.04–0.07 kcal/mol resolution
  reported.
- **ThermoMPNN ΔΔG for hemoglobin** (Fig 5b): C5/C6 — one subunit scored twice,
  the other not at all; check `ddg_summary.csv` for duplicated HBA / missing HBB
  rows. The TTR homotetramer ΔΔG values are **not** affected (single subunit
  type, chain A correct).
- **Contact-network community counts, variant panels** (11–13 Louvain): counts
  themselves were correct; the risk is a raised structure dropping to
  `network=0` via C4.
- **Contact-network community counts and the `network` component, PTM panel**
  (C7): the published networks were built on 504 nodes (modified residue
  deleted) against 508 for the wild type, so the `network` values (0–1.0) did
  not measure a PTM effect. Rebuilt with the modified residue kept, all seven
  PTM networks of the Zenodo 22707618 TTR panel have 508 nodes and 2,144 edges
  with **0 edges different from the wild type**, because PTM-Psi leaves every
  C-alpha at exactly the wild-type position (max displacement 0.0000 Å, 508
  C-alpha, all seven proteoforms). For PTM proteoforms the C-alpha based
  components (`structural`, `network`) and the sequence component are
  therefore identical to the wild type by construction, and the published PTM
  ranking (Fig 4a, pTHR23 0.585) has no basis. The MD, docking and network
  values of the published PTM panel describe deletion mutants.
- **Antibody "2 complexes passing the filter"**: M8 — no filter was applied; the
  "2" is the number of designs written. Hotspots came from a Parker
  hydrophilicity heuristic, not an AI B-cell predictor as documented.
- **DiffSBDD ligands**: H5 — generated for the chain-A centroid of an
  alphabetically-chosen mutant, not the tafamidis/voxelotor pocket.

**Cheapest regeneration:** C1 + C3 re-derive without re-folding (re-run TM-align
with `-ter 0` on the existing PDBs; the ESM2 embeddings are on disk, only the
join changes). C4 then recomputes the impact scores from the existing tables.
H1/H2 require re-docking with a defined box and fixed seed. H3/H4 require
re-running MD — also the only way to replace the 5/8 PTM-trajectory failures.
MD RMSD stage runtimes (Table 2) are not affected by any defect.
