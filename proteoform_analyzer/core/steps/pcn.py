"""Step: Protein Contact Network analysis (PCN-Miner).

Builds residue contact networks (4-8 A), computes centrality measures
(betweenness, closeness, degree, eigenvector) and community detection
(louvain, leiden, infomap) for WT and mutant structures.
"""
from __future__ import annotations

import os
import sys
import logging
import tempfile
import numpy as np
import pandas as pd

from ..pipeline import StepResult
from ._pdb_utils import modified_residues, relabel_modified_residues

log = logging.getLogger("proteoform_analyzer.pcn")


def _vendored_path() -> str:
    return os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                        "_vendored")


def _import_pcn():
    v = _vendored_path()
    pcn_dir = os.path.join(v, "pcn_miner")
    if pcn_dir not in sys.path:
        sys.path.insert(0, pcn_dir)
    import pcn_miner_core
    return pcn_miner_core


def _compute_pcn_graph(pdb_path, pcn_miner, adj_dir, min_t=4.0, max_t=8.0,
                       reference_pdb=None):
    p_name = os.path.basename(pdb_path).replace(".pdb", "")
    out_path = os.path.join(adj_dir, f"{p_name}_adjacency_matrix.txt")

    # The vendored reader keeps only the 20 standard residue names, so a
    # modified amino acid (the PTM-Psi residue) used to vanish from the graph:
    # every PTM network had one node per chain fewer than the wild type. Only
    # the C-alpha position is used, so relabel the residue in a scratch copy
    # (parent name taken from the wild-type reference) and read that instead.
    read_path, tmp = pdb_path, None
    if modified_residues(pdb_path):
        fd, tmp = tempfile.mkstemp(suffix=".pdb")
        os.close(fd)
        changed = relabel_modified_residues(pdb_path, tmp, reference_pdb)
        log.info("%s: kept %d modified residue(s) as network nodes (%s)",
                 p_name, len(changed),
                 ", ".join(f"{c}{n}:{o}->{w}" for c, n, _i, o, w in changed[:4]))
        read_path = tmp
    try:
        atoms = pcn_miner.readPDBFile(read_path)
        residues = pcn_miner.getResidueCoordinates(atoms)
    finally:
        if tmp and os.path.exists(tmp):
            os.remove(tmp)
    dict_res = pcn_miner.associateResidueName(residues)
    residue_names = np.array(list(dict_res.items()))

    if os.path.exists(out_path):
        adj = pcn_miner.read_adj_matrix(out_path)
    else:
        adj = pcn_miner.adjacent_matrix_nonparallel(out_path, residues, p_name, min_t, max_t)
    from networkx import from_numpy_array
    G = from_numpy_array(adj)
    return G, residue_names, p_name


def _centrality(pdb_path, pcn_miner, paths, min_t=4.0, max_t=8.0,
                reference_pdb=None):
    adj_dir = os.path.join(paths["pcn_outputs"], "Adj")
    os.makedirs(adj_dir, exist_ok=True)
    G, residue_names, p_name = _compute_pcn_graph(
        pdb_path, pcn_miner, adj_dir, min_t, max_t, reference_pdb=reference_pdb)
    res_names = np.array(residue_names[:, 1], dtype=str)
    measures = ["betweenness", "closeness", "degree_c", "eigenvector_c"]
    out = {}
    for m in measures:
        outdir = os.path.join(paths["pcn_outputs"], "Centralities", m)
        os.makedirs(outdir, exist_ok=True)
        try:
            fn = getattr(pcn_miner, m)
            vals = fn(G, res_names)
            pcn_miner.save_centralities(outdir, vals, p_name, m)
            out[m] = vals
        except Exception as e:
            log.warning("centrality %s on %s failed: %s", m, p_name, e)
    return out, p_name


def _communities(pdb_path, pcn_miner, paths, min_t=4.0, max_t=8.0,
                 reference_pdb=None):
    adj_dir = os.path.join(paths["pcn_outputs"], "Adj")
    G, residue_names, p_name = _compute_pcn_graph(
        pdb_path, pcn_miner, adj_dir, min_t, max_t, reference_pdb=reference_pdb)
    res_names = np.array(residue_names[:, 1], dtype=str)
    algos = ["louvain", "leiden", "infomap"]
    out = {}
    for algo in algos:
        outdir = os.path.join(paths["pcn_outputs"], "Communities", algo)
        os.makedirs(outdir, exist_ok=True)
        try:
            fn = getattr(pcn_miner, algo)
            labels = fn(G)
            # Robust community count. Some algorithms (louvain on small/degenerate
            # PCNs) can return a Python scalar or a 0-d numpy array, which breaks
            # ``max(labels)`` with "only 0-dimensional arrays can be converted to
            # Python scalars". Normalize to a 1-d int array first.
            labels_arr = np.atleast_1d(np.asarray(labels)).ravel()
            if labels_arr.size == 0:
                log.warning("community %s on %s: no labels returned; skipping.",
                            algo, p_name)
                continue
            n_coms = int(labels_arr.max()) + 1
            pcn_miner.save_labels(outdir, labels, residue_names, p_name, method=algo)
            out[algo] = {"n_communities": n_coms, "labels": labels}
            log.info("%s: %s -> %d communities", p_name, algo, n_coms)
        except ImportError as e:
            # e.g. infomap needs the optional 'wurlitzer' package.
            log.warning("community %s on %s unavailable (%s). Install the "
                        "optional dependency to enable it.", algo, p_name, e)
        except Exception as e:
            log.warning("community %s on %s failed: %s", algo, p_name, e)
    return out, p_name


def run_pcn(config, paths: dict) -> StepResult:
    """Run PCN centrality + community detection on WT, mutants, PTM structures,
    and proteoforms."""
    pcn_miner = _import_pcn()
    pdb_dir = paths["pdbs_monomer"] if config.is_monomer else paths["pdbs"]
    # All current-job structures: canonical WT+mutants (resolved through
    # boltz-experiments first), PTM-modified (ptms/ptms/) and proteoform
    # (proteoforms/) structures — see _structure_source.
    from ._structure_source import iter_all_structure_pdbs
    pdbs = [p for _stem, p in iter_all_structure_pdbs(
        config, paths, "pcn", include_ptms=True, include_proteoforms=True)]

    if not pdbs:
        return StepResult("pcn", "skipped",
                          f"No PDBs in {pdb_dir} (or ptms/ptms, proteoforms)")

    outputs = []
    summary = []
    # Wild-type structure: gives modified residues their parent residue name
    # so network nodes line up with the wild type.
    ref_pdb = next((p for p in pdbs
                    if os.path.basename(p).lower().startswith("wt")), None)
    for pdb in pdbs:
        name = os.path.basename(pdb).replace(".pdb", "")
        log.info("PCN analysis: %s", name)
        centrality, _ = _centrality(pdb, pcn_miner, paths, reference_pdb=ref_pdb)
        comm, _ = _communities(pdb, pcn_miner, paths, reference_pdb=ref_pdb)
        row = {"structure": name}
        for algo, info in comm.items():
            row[f"n_coms_{algo}"] = info["n_communities"]
        summary.append(row)

    df = pd.DataFrame(summary)
    csv = os.path.join(paths["pcn_outputs"], "pcn_summary.csv")
    df.to_csv(csv, index=False)
    outputs.append(csv)

    # plot centrality for WT if consequences available
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        cons = getattr(config, "_consequences", None)
        if cons and config.uniprot_ids:
            cons_df = cons[0]
            wt_name = next((n for n in df["structure"] if n.lower().startswith("wt")), None)
            # `centrality` here is the loop variable left over from the LAST
            # structure processed above, so the figure titled
            # "Betweenness centrality - <WT>" actually showed some mutant's
            # profile. Recompute it for the WT structure.
            wt_centrality = {}
            if wt_name:
                wt_pdb = next((p for p in pdbs
                               if os.path.basename(p)[:-4] == wt_name), None)
                if wt_pdb:
                    wt_centrality, _ = _centrality(wt_pdb, pcn_miner, paths,
                                                   reference_pdb=ref_pdb)
            if wt_name and "betweenness" in wt_centrality:
                vals = wt_centrality["betweenness"]
                # split by chain
                plt.figure(figsize=(10, 5))
                plt.plot(list(vals.values()) if isinstance(vals, dict) else vals, c="purple")
                plt.title(f"Betweenness centrality - {wt_name}")
                plt.xlabel("Residue"); plt.ylabel("Value")
                plt.tight_layout()
                plot_path = os.path.join(paths["pcn_outputs"], "betweenness_wt.svg")
                plt.savefig(plot_path, format="svg")
                plt.savefig(plot_path.replace(".svg", ".png"), dpi=150)
                plt.close()
                outputs.append(plot_path)
    except Exception as e:
        log.warning("centrality plot failed: %s", e)

    return StepResult(
        "pcn", "ok",
        f"PCN analysis on {len(pdbs)} structures "
        f"(centrality + communities)",
        outputs=outputs, data=df,
    )
