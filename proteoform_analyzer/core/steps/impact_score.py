"""Step: composite proteoform impact score.

Reads all prior step outputs and computes a composite impact score that ranks
proteoforms by overall structural/binding/dynamic/network/sequence impact.

Components (each normalized 0-1):
  - structural: |1.0 - TM-score| (0 = no change, 1 = completely different)
  - binding: |affinity_WT - affinity_mut| / max_shift
  - dynamics: RMSD_final / max_RMSD
  - network: |n_coms_WT - n_coms_mut| / max_change
  - sequence: euclidean(emb_WT, emb_mut) / max_dist

Composite = weighted sum (default equal-ish weights, configurable).
"""
from __future__ import annotations

import os
import logging
import numpy as np
import pandas as pd

from ..pipeline import StepResult

log = logging.getLogger("proteoform_analyzer.impact_score")


def _safe_load_csv(path):
    if path and os.path.exists(path):
        try:
            return pd.read_csv(path)
        except Exception:
            return None
    return None


def _wt_reference_names(config) -> set[str]:
    """Lower-cased names that denote the canonical WT reference structure.

    Current naming is ``wt-<uid>-<tag>`` (WT folded once from the first
    subunit); legacy plain ``wt`` is also accepted. PTM-on-WT structures
    (``wt-<uid>-<tag>_<ptm_type>_<RESIDUE>``) and proteoforms
    (``Proteoform_*``) are NOT references — they are scored proteoforms.
    """
    tag = "monomer" if getattr(config, "is_monomer", False) else "tetramer"
    names = {"wt"}
    for uid in (getattr(config, "uniprot_ids", None) or []):
        names.add(f"wt-{uid}-{tag}".lower())
        names.add(f"wt-{uid}".lower())
    return names


def _normalize(series, invert=False):
    """Normalize a pandas Series to 0-1 range."""
    if series is None or series.empty or series.max() == series.min():
        return pd.Series(0.0, index=series.index if series is not None else [])
    norm = (series - series.min()) / (series.max() - series.min())
    return 1.0 - norm if invert else norm


def run_impact_score(config, paths: dict) -> StepResult:
    """Compute composite proteoform impact scores."""
    rd = paths["results"]
    weights = config.impact_weights
    # Normalize weights to sum to 1
    total_w = sum(weights.values())
    if total_w > 0:
        weights = {k: v / total_w for k, v in weights.items()}

    # --- Load all available result CSVs ---
    # TM-scores
    tm_csv = None
    for f in os.listdir(paths.get("tmalign", rd)):
        if f.endswith(".csv") and "tm_scores" in f and "all" not in f:
            tm_csv = os.path.join(paths["tmalign"], f)
            break
    tm_df = _safe_load_csv(tm_csv)

    # Docking
    dock_dir = os.path.join(paths.get("docking", rd), config.docking_engine)
    dock_csv = os.path.join(dock_dir, "docking_summary.csv") if os.path.isdir(dock_dir) else None
    dock_df = _safe_load_csv(dock_csv)
    # docking_summary.csv holds one row per (structure, ligand). With multi-
    # ligand screening the per-structure lookups below take .iloc[0] — an
    # arbitrary ligand, not necessarily the one used for the WT reference — and
    # the normalization constant pools chemically different ligands into one
    # scale. Restrict the binding component to a single ligand.
    if dock_df is not None and "ligand" in dock_df.columns \
            and dock_df["ligand"].nunique() > 1:
        _lig = sorted(str(x) for x in dock_df["ligand"].dropna().unique())[0]
        log.warning("docking_summary.csv contains %d ligands; the impact-score "
                    "binding component uses '%s' only",
                    dock_df["ligand"].nunique(), _lig)
        dock_df = dock_df[dock_df["ligand"].astype(str) == _lig]

    # MD
    md_csv = os.path.join(paths.get("molecular_dynamics", rd), "md_summary.csv")
    md_df = _safe_load_csv(md_csv)

    # PCN
    pcn_csv = os.path.join(paths.get("pcn_outputs", rd), "pcn_summary.csv")
    pcn_df = _safe_load_csv(pcn_csv)

    # ESM2
    esm_npy = os.path.join(paths.get("embeddings", rd), "embeddings.npy")
    esm_labels = os.path.join(paths.get("embeddings", rd), "embedding_labels.csv")
    esm_df = _safe_load_csv(esm_labels)
    esm_emb = None
    if os.path.exists(esm_npy):
        try:
            esm_emb = np.load(esm_npy)
        except Exception:
            pass

    # Pocket drift
    pocket_dir = paths.get("pockets", os.path.join(rd, "pockets"))
    drift_csv = os.path.join(pocket_dir, "pocket_drift.csv")
    drift_df = _safe_load_csv(drift_csv)

    # --- Collect all proteoform names ---
    all_names = set()
    if tm_df is not None and "Mutant" in tm_df.columns:
        all_names.update(tm_df["Mutant"].tolist())
    if dock_df is not None and "structure" in dock_df.columns:
        all_names.update(dock_df["structure"].tolist())
    if md_df is not None and "name" in md_df.columns:
        all_names.update(md_df["name"].tolist())
    if pcn_df is not None and "structure" in pcn_df.columns:
        all_names.update(pcn_df["structure"].tolist())
    if drift_df is not None and "proteoform" in drift_df.columns:
        all_names.update(drift_df["proteoform"].tolist())

    # Remove only the true WT reference (exact match) and the hardcoded
    # reference-PDB controls. PTM-on-WT structures ("wt-..._<ptm>_<residue>")
    # and proteoforms ("Proteoform_*") ARE scored — they are the point of the
    # PTM/proteoform analysis.
    wt_names = _wt_reference_names(config)
    all_names = sorted(n for n in all_names
                       if (n or "").strip().lower() not in wt_names
                       and (n or "").strip().lower() not in ("1a3n", "1f41", "1aie"))
    if not all_names:
        return StepResult("impact_score", "skipped", "No proteoforms to score")

    # --- Build per-proteoform score table ---
    rows = []

    # Get WT reference values.
    #
    # NOTE on the two components that do NOT use a wild-type reference:
    # Eq. 1 of the manuscript defines c_struct(p) = |1 - TM(w, p)| and
    # c_dyn(p) = RMSD_final(p) / max_q RMSD_final(q) — neither subtracts a
    # wild-type value, and the code below matches that definition. The former
    # `wt_tm` / `wt_rmsd` locals were computed and never used, which reads like
    # an unfinished wild-type subtraction and invites a "fix" that would
    # silently redefine the published score. They are removed; the WT rows for
    # TM-score and RMSD are deliberately not read.
    wt_affinity = None
    wt_ncoms = None
    wt_emb = None

    # WT reference rows: exact canonical-WT match only — a PTM-on-WT or
    # proteoform structure must never silently become the baseline.
    if dock_df is not None and "structure" in dock_df.columns and "affinity_kcal_mol" in dock_df.columns:
        wt_rows = dock_df[dock_df["structure"].str.lower().isin(wt_names)]
        if not wt_rows.empty:
            wt_affinity = float(wt_rows.iloc[0]["affinity_kcal_mol"])

    if pcn_df is not None and "structure" in pcn_df.columns:
        wt_rows = pcn_df[pcn_df["structure"].str.lower().isin(wt_names)]
        if not wt_rows.empty:
            for col in ["n_coms_louvain", "n_coms_leiden"]:
                if col in pcn_df.columns:
                    try:
                        wt_ncoms = float(wt_rows.iloc[0][col])
                        break
                    except (ValueError, TypeError):
                        pass

    # WT embedding(s). In a heteromer each subunit has its own WT, and a
    # mutant's ESM2 distance must be measured from ITS OWN subunit's WT:
    # HBB-vs-HBA WT differs mostly by subunit identity, which would swamp the
    # per-variant signal if a single global WT were used. Build a per-subunit
    # map when the embedding table carries a `subunit` column, and keep the
    # first WT row as a monomer/legacy fallback.
    wt_emb_by_subunit = {}
    if esm_df is not None and esm_emb is not None and "label" in esm_df.columns:
        wt_rows = esm_df[esm_df["label"].astype(str).str.upper() == "WT"]
        if not wt_rows.empty:
            wt_idx = wt_rows.index[0]
            if wt_idx < len(esm_emb):
                wt_emb = esm_emb[wt_idx]
            if "subunit" in esm_df.columns:
                for idx in wt_rows.index:
                    if idx < len(esm_emb):
                        su = str(wt_rows.loc[idx, "subunit"])
                        wt_emb_by_subunit.setdefault(su, esm_emb[idx])

    _esm_key_col = ("structure" if (esm_df is not None
                                    and "structure" in esm_df.columns) else "label")

    def _wt_emb_for(structure_name):
        """WT embedding to compare ``structure_name`` against: its own
        subunit's WT when known, else the global WT fallback."""
        if (wt_emb_by_subunit and esm_df is not None
                and "subunit" in esm_df.columns):
            r = esm_df[esm_df[_esm_key_col] == structure_name]
            if not r.empty:
                su = str(r.iloc[0]["subunit"])
                if su in wt_emb_by_subunit:
                    return wt_emb_by_subunit[su]
        return wt_emb

    # Compute max values for normalization
    max_affinity_shift = 1.0
    if dock_df is not None and wt_affinity is not None and "affinity_kcal_mol" in dock_df.columns:
        affs = pd.to_numeric(dock_df["affinity_kcal_mol"], errors="coerce").dropna()
        if len(affs) > 0:
            max_affinity_shift = max(abs(affs.max() - wt_affinity), abs(affs.min() - wt_affinity), 0.1)

    max_rmsd = 1.0
    if md_df is not None and "rmsd_final" in md_df.columns:
        rmsds = pd.to_numeric(md_df["rmsd_final"], errors="coerce").dropna()
        if len(rmsds) > 0:
            max_rmsd = max(rmsds.max(), 0.1)

    max_ncoms_change = 1.0
    if pcn_df is not None and wt_ncoms is not None:
        for col in ["n_coms_louvain", "n_coms_leiden"]:
            if col in pcn_df.columns:
                vals = pd.to_numeric(pcn_df[col], errors="coerce").dropna()
                if len(vals) > 0:
                    max_ncoms_change = max(abs(vals.max() - wt_ncoms), abs(vals.min() - wt_ncoms), 1.0)
                    break

    max_emb_dist = 1.0
    if esm_emb is not None and (wt_emb is not None or wt_emb_by_subunit):
        dists = []
        for nm in all_names:
            w = _wt_emb_for(nm)
            if w is None:
                continue
            r = esm_df[esm_df[_esm_key_col] == nm] if esm_df is not None else None
            if r is None or r.empty:
                continue
            idx = r.index[0]
            if idx < len(esm_emb):
                dists.append(float(np.linalg.norm(esm_emb[idx] - w)))
        max_emb_dist = max(max(dists), 0.1) if dists else 1.0

    for name in all_names:
        scores = {}

        # Structural: |1.0 - TM-score|
        if tm_df is not None and "Mutant" in tm_df.columns and "TM-score" in tm_df.columns:
            row = tm_df[tm_df["Mutant"] == name]
            if not row.empty:
                tm = float(row.iloc[0]["TM-score"])
                scores["structural"] = abs(1.0 - tm)
            else:
                scores["structural"] = float("nan")  # not measured (see note below)
        else:
            scores["structural"] = float("nan")  # not measured (see note below)

        # Binding: |affinity_WT - affinity_mut| / max_shift
        if dock_df is not None and "structure" in dock_df.columns and "affinity_kcal_mol" in dock_df.columns and wt_affinity is not None:
            row = dock_df[dock_df["structure"] == name]
            if not row.empty:
                try:
                    aff = float(row.iloc[0]["affinity_kcal_mol"])
                    scores["binding"] = abs(wt_affinity - aff) / max_affinity_shift
                except (ValueError, TypeError):
                    scores["binding"] = float("nan")  # not measured (see note below)
            else:
                scores["binding"] = float("nan")  # not measured (see note below)
        else:
            scores["binding"] = float("nan")  # not measured (see note below)

        # Dynamics: RMSD_final / max_RMSD
        if md_df is not None and "name" in md_df.columns and "rmsd_final" in md_df.columns:
            row = md_df[md_df["name"] == name]
            if not row.empty:
                try:
                    rmsd = float(row.iloc[0]["rmsd_final"])
                    scores["dynamics"] = rmsd / max_rmsd
                except (ValueError, TypeError):
                    scores["dynamics"] = float("nan")  # not measured (see note below)
            else:
                scores["dynamics"] = float("nan")  # not measured (see note below)
        else:
            scores["dynamics"] = float("nan")  # not measured (see note below)

        # Network: |n_coms_WT - n_coms_mut| / max_change
        if pcn_df is not None and "structure" in pcn_df.columns and wt_ncoms is not None:
            row = pcn_df[pcn_df["structure"] == name]
            if not row.empty:
                for col in ["n_coms_louvain", "n_coms_leiden"]:
                    if col in row.columns:
                        try:
                            ncoms = float(row.iloc[0][col])
                            scores["network"] = abs(wt_ncoms - ncoms) / max_ncoms_change
                            break
                        except (ValueError, TypeError):
                            scores["network"] = float("nan")  # not measured (see note below)
            else:
                scores["network"] = float("nan")  # not measured (see note below)
        else:
            scores["network"] = float("nan")  # not measured (see note below)

        # Sequence: euclidean(emb_WT, emb_mut) / max_dist, measured against the
        # mutant's OWN subunit WT (see _wt_emb_for).
        _wt_e = _wt_emb_for(name) if (esm_df is not None and esm_emb is not None
                                      and "label" in esm_df.columns) else None
        if _wt_e is not None:
            # Join on the canonical structure stem when the embedding table
            # carries one. The "label" column holds mutation strings
            # ("A65D", "WT"), which never equal a structure name such as
            # "Mut_P02766_A65D-tetramer", so this lookup used to miss every row.
            row = esm_df[esm_df[_esm_key_col] == name]
            if not row.empty:
                idx = row.index[0]
                if idx < len(esm_emb):
                    dist = np.linalg.norm(esm_emb[idx] - _wt_e)
                    scores["sequence"] = dist / max_emb_dist
                else:
                    scores["sequence"] = float("nan")  # not measured (see note below)
            else:
                scores["sequence"] = float("nan")  # not measured (see note below)
        else:
            scores["sequence"] = float("nan")  # not measured (see note below)

        # Store raw per-component scores; composite is computed after we know
        # which components are informative across the whole proteoform set.
        scores["proteoform"] = name
        rows.append(scores)

    df = pd.DataFrame(rows)

    component_cols = ["structural", "binding", "dynamics", "network", "sequence"]
    present_cols = [c for c in component_cols if c in df.columns]

    # --- Drop degenerate components before building the composite ---
    # A component is "degenerate" locally when it carries no discriminative
    # signal: every proteoform gets the same value (e.g. TM-score is 1.0 for
    # all mutants because local mutant structures share the WT backbone, so
    # |1-TM| == 0 everywhere). Including such a component only dilutes the
    # composite with a constant, so we drop it and renormalize the weights
    # over the surviving informative components. This keeps the ranking driven
    # by the components that actually differ per proteoform. Locally, that is
    # the ESM2 sequence-embedding distance (the "sequence" component); the four
    # backbone-based components (structural/binding/dynamics/network) are all
    # degenerate because the local mutant structures share the WT backbone.
    # NOTE: ddG (the separate `ddg` step) is NOT one of the impact components.
    informative_cols = []
    degenerate_cols = []
    for c in present_cols:
        # Judge discrimination only on the proteoforms that actually HAVE a
        # value. fillna(0.0) made a component whose measurement failed for some
        # panel members look informative purely because of the missing-data
        # zeros it injected.
        col = pd.to_numeric(df[c], errors="coerce").dropna()
        if col.nunique(dropna=True) > 1 and float(col.abs().sum()) > 0.0:
            informative_cols.append(c)
        else:
            degenerate_cols.append(c)

    # Renormalize weights over surviving informative components.
    surv_weight_total = sum(weights.get(c, 0.0) for c in informative_cols)
    if informative_cols and surv_weight_total > 0:
        eff_weights = {c: weights.get(c, 0.0) / surv_weight_total for c in informative_cols}
    elif informative_cols:
        # informative components exist but all had zero configured weight ->
        # fall back to equal weighting so they still rank the proteoforms
        eff_weights = {c: 1.0 / len(informative_cols) for c in informative_cols}
    else:
        eff_weights = {}

    if eff_weights:
        # Per-proteoform active set. A component that was never measured for
        # this proteoform (failed MD trajectory, failed docking, missing PCN
        # row) is EXCLUDED and the surviving weights are renormalized for that
        # row. Substituting 0.0 scored a failed measurement as "no
        # perturbation" — the minimum of the scale — which silently ranks every
        # proteoform whose measurement failed below every proteoform whose
        # measurement succeeded.
        vals = {c: pd.to_numeric(df[c], errors="coerce") for c in eff_weights}
        wsum = sum(vals[c].notna() * w for c, w in eff_weights.items())
        acc = sum(vals[c].fillna(0.0) * w for c, w in eff_weights.items())
        df["composite"] = (acc / wsum).where(wsum > 0)
        df["n_components_used"] = sum(vals[c].notna().astype(int)
                                      for c in eff_weights)
    else:
        # Nothing informative at all -> no composite is defined (not zero).
        df["composite"] = float("nan")
        df["n_components_used"] = 0

    # Sort by composite score descending
    df = df.sort_values("composite", ascending=False).reset_index(drop=True)

    # Reorder columns
    cols = ["proteoform", "structural", "binding", "dynamics", "network",
            "sequence", "composite", "n_components_used"]
    df = df[[c for c in cols if c in df.columns]]

    out_dir = paths.get("impact", os.path.join(rd, "impact_scores"))
    os.makedirs(out_dir, exist_ok=True)
    csv = os.path.join(out_dir, "proteoform_impact_scores.csv")
    df.to_csv(csv, index=False)

    # Sidecar metadata: record which components contributed vs were dropped and
    # the effective (renormalized) weights, so the GUI/report can explain the
    # score composition honestly instead of implying all components were used.
    meta = pd.DataFrame(
        [
            {
                "component": c,
                "used": c in informative_cols,
                "effective_weight": eff_weights.get(c, 0.0),
                "configured_weight": weights.get(c, 0.0),
                "n_measured": int(pd.to_numeric(df[c], errors="coerce").notna().sum()),
                "n_missing": int(pd.to_numeric(df[c], errors="coerce").isna().sum()),
            }
            for c in present_cols
        ]
    )
    meta_csv = os.path.join(out_dir, "impact_score_components.csv")
    try:
        meta.to_csv(meta_csv, index=False)
    except Exception:
        meta_csv = None

    outputs = [csv] + ([meta_csv] if meta_csv else [])
    if degenerate_cols:
        detail = (
            f"Computed impact scores for {len(df)} proteoforms "
            f"(top: {df.iloc[0]['proteoform'] if len(df) else 'N/A'} = "
            f"{df.iloc[0]['composite']:.3f}); "
            f"used components: {', '.join(informative_cols) or 'none'}; "
            f"dropped degenerate (no local signal): {', '.join(degenerate_cols)}"
        )
    else:
        detail = (
            f"Computed impact scores for {len(df)} proteoforms "
            f"(top: {df.iloc[0]['proteoform'] if len(df) else 'N/A'} = "
            f"{df.iloc[0]['composite']:.3f})"
        )

    return StepResult(
        "impact_score", "ok", detail,
        outputs=outputs, data=df,
    )
