---
title: Proteoform Analyzer
emoji: 🧬
colorFrom: indigo
colorTo: green
sdk: gradio
sdk_version: 5.39.0
python_version: "3.11"
app_file: app.py
pinned: false
license: mit
suggested_hardware: zero-a10g
short_description: An AI-powered tool to analyze proteoform effects.
---

## Documentation
- [User Manual](./manual.pdf)
- [Supplementary Materials](./supplementary.pdf)

## Notes for Reviewers
Both documents are hosted in this repository for peer-review purposes.

# Proteoform Analyzer

An AI-assisted tool to analyze the effects of single-point mutations,
post-translational modifications (PTMs), and their pairwise combinations
(proteoforms) on proteins of arbitrary oligomeric state (monomers, dimers,
tetramers, hexamers, …).

## Running on this Space (ZeroGPU)

This Space uses **ZeroGPU**: a GPU is attached only for the duration of the
in-process model calls (ESM2 sequence embedding and the ESM2 zero-shot ddG
scorer), which are wrapped with `@spaces.GPU` in `app.py`.

**What runs here out of the box (CPU/GPU, no extra setup):**

- Sequence retrieval, mutation & proteoform enumeration
- ESM2 embeddings + UMAP variant map (GPU-accelerated)
- ESM2 zero-shot ddG stability scores (GPU-accelerated)
- Protein-contact-network (PCN) centralities & communities
- TM-score comparison, impact scoring, and all tables / interactive plots
- 3D structure viewer, including docked receptor+ligand and antibody complexes
  when those result files are present

**What needs extra configuration (degrades cleanly with a message otherwise):**

- **FoldX ΔΔG** — not bundled (academic licence); see the dedicated
  [FoldX installation](#foldx-installation-required-for-foldx-ddg) section below.
- **Boltz-2 folding & docking** — set a Space secret `BOLTZ_API_KEY` (and add
  `boltz-api` to `requirements.txt`) to use the hosted Boltz API. Without a key,
  mutant/proteoform structures fall back to side-chain grafting onto the WT
  backbone (TM-score == 1.0 by construction; the app shows a prominent banner
  explaining this).
- **AutoDock Vina docking**, **Molecular Dynamics**, **DiffSBDD / GNN ligand
  design**, and **RFAntibody antibody design** need additional native binaries
  and/or heavy Python wheels that are not installed on the default Space build.

See **DEPLOY_HF_ZEROGPU.md** in this repo for the full deployment guide and the
"what runs where" matrix, and **CHANGES_zerogpu.md** for the list of changes
made to enable Spaces deployment.

## Local use

Python 3.11 is the tested interpreter (same as the Space and the Docker image).
Run from the repository root so the vendored back-ends under
`proteoform_analyzer/_vendored/` (TM-align, P2Rank, ThermoMPNN, DiffSBDD,
RFAntibody) are found in place:

```bash
# exactly the Docker image's CPU dependency set (pinned + fully locked)
pip install -r docker/requirements-cpu.txt -c docker/constraints-cpu.txt
# (or the Space's lean set:  pip install -r requirements.txt)

python app.py                             # Gradio GUI on http://localhost:7860
python -m proteoform_analyzer.cli --help  # command-line interface
```

`pip install ./proteoform_analyzer` builds a small (~1.3 MB) wheel with the
`proteoform-analyzer` console script and the in-process vendored helpers
(ptmpsi, pcn_miner, reference ligands, TM-align). The heavy back-ends (P2Rank,
ThermoMPNN, DiffSBDD, RFAntibody; ~600 MB) are deliberately **not** in the
wheel: use a checkout or the Docker image for those steps. Without them the
affected steps degrade with a message.

## FoldX installation (required for FoldX ΔΔG)

FoldX predicts the change in folding free energy ($\Delta\Delta G$) of missense
variants and of PTM mimetic substitutions (phosphorylation → Glu, acetylation
→ Gln). **FoldX is *not* bundled with ProteoformAnalyzer** — including in the
Docker image — because its licence forbids redistribution. You must obtain your
own copy; the app degrades cleanly (FoldX rows are simply absent from the ΔΔG
table) if it is not configured.

1. **Download** FoldX from the official site:
   <https://foldxsuite.cemm.at/>. Academic users register for the free
   academic licence, then download the Linux binary package (e.g.
   `FoldX5_Linux64.zip`).

2. **Install** the binary and its rotamer library:

   ```bash
   unzip FoldX5_Linux64.zip
   # the binary is 64-bit Linux executable `foldx_20251209` (name varies by release)
   mkdir -p "$HOME/foldx"
   cp foldx_20251209 "$HOME/foldx/foldx"
   chmod +x "$HOME/foldx/foldx"
   # rotabase.txt must sit NEXT TO the binary (same directory);
   # it is included in the downloaded FoldX package
   cp rotabase.txt "$HOME/foldx/rotabase.txt"
   ```

   If `rotabase.txt` is missing, FoldX fails on the first `RepairPDB` call.

3. **Configure** — ProteoformAnalyzer resolves the FoldX binary in this order:

   1. the `foldx_binary` field of the analysis configuration,
   2. the `FOLDX_BINARY` environment variable,
   3. a `foldx` executable on the system `PATH`.

   Pick whichever suits your setup:

   ```bash
   # option A — environment variable (works for GUI and CLI)
   export FOLDX_BINARY="$HOME/foldx/foldx"

   # option B — GUI: paste the path in the "FoldX binary path" field
   #           on the Setup tab

   # option C — CLI flag
   python -m proteoform_analyzer.cli run ... --foldx-binary "$HOME/foldx/foldx"
   ```

   Related CLI options: `--foldx-rotabase` (explicit path to `rotabase.txt`)
   and `--foldx-n-runs` (number of BuildModel runs per structure).

4. **Verify** the installation:

   ```bash
   "$HOME/foldx/foldx" --version   # prints the FoldX version banner
   ```

   then run a small analysis and check that `ddg_summary.csv` contains rows
   with `method = foldx_mimetic` (PTM proteoforms) or FoldX variant rows
   alongside the ThermoMPNN predictions.

**Docker users:** mount your FoldX directory read-only at `/opt/foldx`
(it is on the image's `PATH`, so a binary named `foldx` is found
automatically) -- no image rebuild required:

```bash
docker run --rm -p 7860:7860 \
    -v "$HOME/foldx:/opt/foldx:ro" \
    proteoform-analyzer:cpu
# binary kept under its release name? point at it explicitly:
#   -e FOLDX_BINARY=/opt/foldx/foldx_20251209
```

With compose: `FOLDX_DIR=$HOME/foldx docker compose up cpu` (see below).

## Docker installation

One `Dockerfile` with two targets, built from Ubuntu 22.04 (linux/amd64 only:
the vendored TM-align binary and several wheels are x86_64).

| target | base image | torch | what it adds |
|---|---|---|---|
| `cpu` | `ubuntu:22.04` | 2.8.0+cpu | GUI + CLI, ESM2, ThermoMPNN, DiffSBDD (CPU), UMAP, PCN (louvain / leiden / infomap), TM-align, P2Rank (OpenJDK 17), Open Babel, AutoDock Vina + meeko, OpenMM + mdtraj, MHCflurry models |
| `gpu` | `nvidia/cuda:12.8.1-base-ubuntu22.04` | 2.8.0+cu128 | everything in `cpu` on CUDA 12.8, the OpenMM CUDA platform, the RFAntibody Python 3.10 venv (`uv sync --frozen` from the vendored `uv.lock`: torch 2.3.1+cu118, dgl 2.4.0+cu118) and, by default, the RFAntibody weights (785 MB) |

Pinned dependency sets live in `docker/`: `requirements-app.txt` (shared),
`requirements-cpu.txt` / `requirements-gpu.txt` (torch flavour) and
`constraints-cpu.txt` / `constraints-gpu.txt` (the full transitive lock). The
root `requirements.txt` is the Hugging Face Space's build file and is **not**
used by the image.

**Prerequisites**

- Docker Engine 23+ / Docker Desktop with BuildKit (default since 23.0) and
  Compose v2.
- `gpu` target only: NVIDIA driver **>= 570** (CUDA 12.8) and the
  [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)
  (`docker run --rm --gpus all nvidia/cuda:12.8.1-base-ubuntu22.04 nvidia-smi` must work).
- A checkout with the Git LFS objects pulled (`git lfs install && git lfs pull`):
  everything under `proteoform_analyzer/_vendored/` is LFS-tracked.
- Free disk (estimates): ~10 GB for `cpu`, ~35 GB for `gpu` (image + build cache).

**Build**

```bash
# CPU image
docker build --target cpu -t proteoform-analyzer:cpu .

# GPU image, RFAntibody weights baked in (default)
docker build --target gpu -t proteoform-analyzer:gpu .

# GPU image without the weights (fetched on the first antibody run instead)
docker build --target gpu --build-arg DOWNLOAD_WEIGHTS=false -t proteoform-analyzer:gpu .
```

Other build args: `DOWNLOAD_MHCFLURRY_MODELS=true|false` (MHC-I models,
160 MB download, default true), `PREFETCH_ESM2=true|false` (bake the 2.5 GB
ESM2-650M checkpoint into the image, default false: it is downloaded on first
use into the cache volume), `APP_UID` (runtime user id, default 1000).

**Run**

```bash
# GUI on http://localhost:7860, results kept in ./results on the host
docker run --rm -p 7860:7860 -v "$(pwd)/results:/app/results" proteoform-analyzer:cpu
docker run --rm --gpus all -p 7860:7860 -v "$(pwd)/results:/app/results" proteoform-analyzer:gpu

# CLI instead of the GUI (first argument `cli`; everything after it goes to the CLI)
docker run --rm -v "$(pwd)/results:/app/results" proteoform-analyzer:cpu \
    cli run --fast --protein hemoglobin

# any other command is executed as-is
docker run --rm -it proteoform-analyzer:gpu bash

# hosted Boltz-2 API, FoldX
docker run --rm --gpus all -p 7860:7860 \
    -e BOLTZ_API_KEY="$BOLTZ_API_KEY" \
    -v "$HOME/foldx:/opt/foldx:ro" \
    proteoform-analyzer:gpu
```

The container runs as the unprivileged user `app` (UID 1000), so a host
directory mounted at `/app/results` must be writable by that UID. Pipeline
output goes to `/app/results/<analysis name>/`. A `HEALTHCHECK` polls the GUI
port; containers started in `cli` mode report healthy without it.

**Compose**

```bash
docker compose up --build cpu      # or: docker compose up --build gpu
docker compose run --rm cpu cli run --fast --protein hemoglobin
docker compose down                # named volumes (results, cache, ...) are kept
```

Settings are read from the shell or a `.env` file next to
`docker-compose.yml`: `PROTEOFORM_PORT` (host port, default 7860),
`RESULTS_DIR` (host directory for results; default the named volume
`results`), `FOLDX_DIR` (host FoldX directory, mounted read-only at
`/opt/foldx`; default an empty volume, so FoldX steps skip), `FOLDX_BINARY`,
`BOLTZ_API_KEY` (passed through only when set) and `DOWNLOAD_WEIGHTS` (gpu
build arg). The `cache` volume keeps the ESM2 checkpoint between runs; the
`gpu` service also keeps the RFAntibody weights in a volume.

```bash
FOLDX_DIR=$HOME/foldx RESULTS_DIR=./results docker compose up --build gpu
```

**Expected image sizes** (estimates, not measured: no image was built while
preparing these files). `cpu`: about 3-4 GB (0.62 GB of Python wheels before
extraction). `gpu`: about 14-18 GB with weights (4.4 GB of wheels for the main
environment, about 3 GB for the RFAntibody venv, 785 MB of weights). Add
2.5 GB to either image with `PREFETCH_ESM2=true`.

**First build checklist** (the image was validated statically only: Dockerfile
lint, build-context and COPY-source checks, `pip --dry-run` resolution and
`docker compose config`; nothing below has been run yet)

1. `git lfs pull`, then check that
   `proteoform_analyzer/_vendored/RFantibody/scripts/examples/example_inputs/`
   contains `h-NbBCII10.pdb` and `hu-4D5-8_Fv.pdb`. `.gitignore` currently
   excludes that directory, so a fresh clone does not have it and the antibody
   step skips.
2. `docker build --target cpu -t proteoform-analyzer:cpu .` completes; the
   system layer prints `openjdk version "17...` and the paths of `vina` and
   `obabel`, and `pip check` prints no warning.
3. `docker run --rm proteoform-analyzer:cpu python -c "import torch, torch_scatter, esm, umap, cdlib, infomap, openmm, mdtraj, meeko, mhcflurry, gradio; print(torch.__version__)"` prints `2.8.0+cpu`.
4. `docker run --rm -p 7860:7860 proteoform-analyzer:cpu` serves the GUI and
   `docker ps` shows the container as `healthy` after a few minutes. One
   warning about RFAntibody weights on the cpu image is expected.
5. `docker run --rm proteoform-analyzer:cpu cli run --fast --protein hemoglobin`
   finishes and writes `step_status.csv`; check that the TM-score, pocket
   (P2Rank) and docking (Vina) rows are not skipped.
6. `docker build --target gpu -t proteoform-analyzer:gpu .` completes; the
   RFAntibody step prints `rfantibody venv: torch 2.3.1+cu118 | dgl 2.4.0+cu118`.
7. `docker run --rm --gpus all proteoform-analyzer:gpu python -c "import torch; print(torch.cuda.is_available(), torch.version.cuda)"` prints `True 12.8`.
8. `docker run --rm --gpus all proteoform-analyzer:gpu /app/proteoform_analyzer/_vendored/RFantibody/.venv/bin/python -c "import torch, dgl; print(torch.cuda.is_available())"` prints `True`.
9. Optional: `docker compose up --build gpu` with `FOLDX_DIR` set, then
   confirm `ddg_summary.csv` contains FoldX rows.
