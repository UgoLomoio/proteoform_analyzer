"""Shared structure/PDB utilities.

Houses helpers used by multiple steps:
  - ``fetch_reference_pdb``: download a reference/co-crystal PDB (used ONLY for
    known-binding-site alignment and optional validation, NOT as a structure
    source). This is the internal PDB-fetch retained after removing the
    ``local_pdb`` structure source.
  - ``cif_to_pdb``: convert a Boltz-2 (mmCIF) prediction to PDB so the rest of
    the pipeline (PTM-Psi, TM-align, PCN, docking, pocket) keeps working on the
    canonical ``.pdb`` filenames.
  - sequence helpers for applying single-point mutations.
"""
from __future__ import annotations

import os
import shutil
import logging

log = logging.getLogger("proteoform_analyzer.pdb_utils")


# ---------------------------------------------------------------------------
# Three-letter -> one-letter residue code (Biopython-version robust)
# ---------------------------------------------------------------------------
# Bio.PDB.Polypeptide.three_to_one was removed in newer Biopython. Prefer the
# data table, fall back to the older function, then to a builtin map.
try:  # Biopython >= 1.80
    from Bio.Data.PDBData import protein_letters_3to1 as _AA3TO1
except Exception:  # pragma: no cover
    try:
        from Bio.Data.SCOPData import protein_letters_3to1 as _AA3TO1  # type: ignore
    except Exception:
        _AA3TO1 = {}

_AA3TO1_FALLBACK = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V", "MSE": "M", "SEC": "U", "PYL": "O",
}


def three_to_one(resname: str, default: str = "X") -> str:
    """Convert a 3-letter residue name to its 1-letter code.

    Robust across Biopython versions; unknown residues return ``default``.
    """
    key = (resname or "").strip().upper()
    aa = _AA3TO1.get(key) if _AA3TO1 else None
    if aa:
        return aa
    return _AA3TO1_FALLBACK.get(key, default)


# ---------------------------------------------------------------------------
# Modified amino acids (PTM-Psi output, MSE, ...)
# ---------------------------------------------------------------------------
# PTM-Psi writes a modified residue as an ATOM record under the non-standard
# name "PTM". Steps that kept only the 20 standard names silently deleted that
# residue, so the "PTM proteoform" they analysed was a one-residue-per-chain
# deletion mutant. A residue is part of the polypeptide when it carries the
# backbone triplet N, CA, C, whatever its name or record type; waters, ions,
# heme and ligands have no such triplet.

STANDARD_AA3 = frozenset(
    "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP "
    "TYR VAL".split())
_BACKBONE = frozenset(("N", "CA", "C"))


def _residue_records(pdb_path: str):
    """Yield ``(key, resname, atom_names)`` per residue, in file order.

    ``key`` is ``(chain, resseq, icode)``. Text parsing only (no Biopython),
    so it is usable from steps that must not import it.
    """
    order: list = []
    seen: dict = {}
    with open(pdb_path) as fh:
        for line in fh:
            if not line.startswith(("ATOM", "HETATM")):
                continue
            try:
                key = (line[21], int(line[22:26]), line[26].strip())
            except ValueError:
                continue
            name = line[17:20].strip()
            rec = seen.get((key, name))
            if rec is None:
                rec = (key, name, set())
                seen[(key, name)] = rec
                order.append(rec)
            rec[2].add(line[12:16].strip())
    return order


def modified_residues(pdb_path: str) -> list:
    """Polypeptide residues whose name is not one of the 20 standard ones.

    Returns ``[(chain, resseq, icode, resname), ...]`` in file order.
    """
    out = []
    for (chain, resseq, icode), name, atoms in _residue_records(pdb_path):
        if name not in STANDARD_AA3 and _BACKBONE <= atoms:
            out.append((chain, resseq, icode, name))
    return out


def protein_residue_select():
    """Bio.PDB ``Select`` keeping standard residues and modified amino acids.

    Drops waters, ions, heme and other ligands, but not a modified residue
    that belongs to the chain.
    """
    from Bio.PDB import Select
    from Bio.PDB.Polypeptide import is_aa

    class _ProteinSelect(Select):
        def accept_residue(self, residue):
            if is_aa(residue, standard=True):
                return True
            return all(a in residue for a in _BACKBONE)

    return _ProteinSelect()


def relabel_modified_residues(src: str, dst: str, reference: str | None = None,
                              placeholder: str = "ALA") -> list:
    """Write ``src`` to ``dst`` with modified residues renamed to a standard name.

    For tools that only recognise the 20 standard names and use nothing but
    the C-alpha position (the contact network). The parent residue name is
    read from ``reference`` (the wild-type structure, same chain and number)
    so node labels line up with the wild type; where it is unavailable the
    ``placeholder`` is used. Returns the relabelled residues as
    ``[(chain, resseq, icode, old_name, new_name), ...]``.
    """
    mods = {(c, n, i): old for c, n, i, old in modified_residues(src)}
    parent = {}
    if reference and mods:
        for key, name, _atoms in _residue_records(reference):
            if name in STANDARD_AA3:
                parent[key] = name
    changed = []
    with open(src) as fin, open(dst, "w") as fout:
        for line in fin:
            if line.startswith(("ATOM", "HETATM")):
                try:
                    key = (line[21], int(line[22:26]), line[26].strip())
                except ValueError:
                    key = None
                if key in mods and line[17:20].strip() == mods[key]:
                    new = parent.get(key, placeholder)
                    line = line[:17] + new.rjust(3) + line[20:]
                    if not any(k[:3] == key for k in changed):
                        changed.append((*key, mods[key], new))
            fout.write(line)
    return changed


# ---------------------------------------------------------------------------
# Reference PDB fetch (internal; not a user-facing structure source)
# ---------------------------------------------------------------------------

def fetch_reference_pdb(pdb_id: str, out_dir: str) -> str:
    """Download a reference PDB directly from RCSB (cached).

    Used for known-binding-site alignment (e.g. 5E83 voxelotor, 4DST tafamidis)
    and optional validation. Returns a clean ``.pdb`` path.
    Uses direct HTTP download instead of Biopython PDBList to avoid mirror issues.
    """
    import httpx
    os.makedirs(out_dir, exist_ok=True)
    target = os.path.join(out_dir, f"{pdb_id.lower()}.pdb")
    if os.path.exists(target):
        log.info("Reference PDB %s cached at %s", pdb_id, target)
        return target
    
    # Try direct download from RCSB
    url = f"https://files.rcsb.org/download/{pdb_id.upper()}.pdb"
    log.info("Downloading PDB structure '%s' from %s", pdb_id.upper(), url)
    
    try:
        with httpx.stream("GET", url, follow_redirects=True, timeout=30.0) as response:
            response.raise_for_status()
            with open(target, "wb") as f:
                for chunk in response.iter_bytes(chunk_size=8192):
                    f.write(chunk)
        
        # Verify the file is valid (has ATOM records)
        with open(target, "r") as f:
            content = f.read()
            if "ATOM" not in content and "HETATM" not in content:
                os.remove(target)
                raise ValueError("Downloaded file contains no ATOM/HETATM records")
        
        log.info("Downloaded reference PDB %s -> %s", pdb_id.upper(), target)
        return target
        
    except Exception as e:
        log.warning("Direct download failed for %s: %s", pdb_id.upper(), e)
        raise FileNotFoundError(f"Could not download reference PDB {pdb_id.upper()}: {e}")

# ---------------------------------------------------------------------------
# CIF -> PDB conversion (Boltz-2 output normalization)
# ---------------------------------------------------------------------------

def cif_to_pdb(cif_path: str, pdb_path: str) -> str:
    """Convert an mmCIF structure to PDB.

    Prefers gemmi (robust, preserves chain ids); falls back to Biopython
    ``MMCIFParser`` + ``PDBIO``. Returns ``pdb_path`` on success, else raises.
    """
    os.makedirs(os.path.dirname(os.path.abspath(pdb_path)), exist_ok=True)
    # Try gemmi first (if available)
    try:
        import gemmi
        st = gemmi.read_structure(cif_path)
        st.setup_entities()
        st.write_pdb(pdb_path)
        if os.path.exists(pdb_path) and os.path.getsize(pdb_path) > 0:
            return pdb_path
    except Exception as e:  # pragma: no cover - gemmi optional
        log.debug("gemmi CIF->PDB unavailable/failed (%s); using biopython", e)

    # Biopython fallback
    from Bio.PDB import MMCIFParser, PDBIO
    parser = MMCIFParser(QUIET=True)
    structure = parser.get_structure("boltz", cif_path)
    io = PDBIO()
    io.set_structure(structure)
    io.save(pdb_path)
    if not (os.path.exists(pdb_path) and os.path.getsize(pdb_path) > 0):
        raise RuntimeError(f"CIF->PDB conversion produced empty file: {pdb_path}")
    return pdb_path


# ---------------------------------------------------------------------------
# Sequence helpers
# ---------------------------------------------------------------------------

def apply_mutation(seq: str, mut: str) -> str:
    """Apply a single-point mutation 'XnnY' (1-based) to a sequence.

    'WT' returns the sequence unchanged. Out-of-range positions are ignored
    (returns the original sequence) so a bad mutation never crashes folding.
    """
    if not mut or mut.upper() == "WT":
        return seq
    try:
        pos = int(mut[1:-1])
        new = mut[-1]
    except (ValueError, IndexError):
        log.warning("Could not parse mutation '%s'; leaving sequence unchanged", mut)
        return seq
    if pos < 1 or pos > len(seq):
        log.warning("Mutation %s out of range for sequence length %d; unchanged", mut, len(seq))
        return seq
    return seq[:pos - 1] + new + seq[pos:]
