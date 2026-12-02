"""app.py start-up (interface audit #8, #9, #27, #28) and deploy_to_hf.sh (#15).

Both are exercised on throw-away copies under tmp_path; the real repository,
its .git and the vendored RFantibody tree are never touched. No network.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import REPO, requires_gradio

FAKE_WEIGHTS_SCRIPT = """#!/bin/bash
# Same guard as the vendored include/download_weights.sh; 'downloads' by touch.
currdir=$(cd `dirname $0` && pwd) &&
if [ ! -d "${currdir}/../weights" ]; then
    mkdir -p ${currdir}/../weights && cd ${currdir}/../weights &&
    touch RFdiffusion_Ab.pt ProteinMPNN_v48_noise_0.2.pt RF2_ab.pt
else
    echo "Weights directory already exists! Skipping download."
fi
"""


def _app_sandbox(tmp_path, with_rfantibody: bool, empty_weights_dir: bool = False) -> Path:
    """Copy app.py + the package (without _vendored) into tmp_path."""
    root = tmp_path / "space"
    root.mkdir()
    shutil.copy2(REPO / "app.py", root / "app.py")
    shutil.copytree(REPO / "proteoform_analyzer", root / "proteoform_analyzer",
                    ignore=shutil.ignore_patterns("_vendored", "__pycache__", ".venv"),
                    symlinks=True)
    if with_rfantibody:
        rf = root / "proteoform_analyzer" / "_vendored" / "RFantibody"
        (rf / "include").mkdir(parents=True)
        (rf / "src").mkdir()
        (rf / "include" / "download_weights.sh").write_text(FAKE_WEIGHTS_SCRIPT)
        if empty_weights_dir:
            (rf / "weights").mkdir()
    return root


def _import_app(root: Path, extra_env=None):
    env = {k: v for k, v in os.environ.items()
           if k not in ("PROTEOFORM_ZEROGPU", "SPACES_ZERO_GPU", "SPACE_ZERO_GPU")}
    env.update(extra_env or {})
    code = ("import sys, os; sys.path.insert(0, os.getcwd()); import app; "
            "print('ZEROGPU=' + os.environ.get('PROTEOFORM_ZEROGPU', ''))")
    return subprocess.run([sys.executable, "-c", code], cwd=root, env=env,
                          capture_output=True, text=True, timeout=300)


@requires_gradio
def test_app_imports_without_rfantibody(tmp_path):
    """#9: RFantibody is optional; its absence must not stop the UI."""
    root = _app_sandbox(tmp_path, with_rfantibody=False)
    r = _import_app(root)
    assert r.returncode == 0, r.stderr[-1500:]


@requires_gradio
@pytest.mark.parametrize("empty_weights_dir", [False, True])
def test_app_weights_provisioning_actually_downloads(tmp_path, empty_weights_dir):
    """#8: the download script is a no-op when weights/ exists, so app.py must
    not create it first (and must cope with an already-present EMPTY dir, which
    is the state of the user's working tree)."""
    root = _app_sandbox(tmp_path, with_rfantibody=True, empty_weights_dir=empty_weights_dir)
    r = _import_app(root)
    assert r.returncode == 0, r.stderr[-1500:]
    w = root / "proteoform_analyzer" / "_vendored" / "RFantibody" / "weights"
    assert (w / "RFdiffusion_Ab.pt").exists(), r.stdout[-800:]


@requires_gradio
def test_spaces_package_alone_does_not_enable_zerogpu(tmp_path):
    """#27: an importable `spaces` package is not a ZeroGPU runtime."""
    root = _app_sandbox(tmp_path, with_rfantibody=False)
    (root / "spaces.py").write_text("def GPU(*a, **k):\n"
                                    "    return a[0] if a and callable(a[0]) else (lambda f: f)\n")
    r = _import_app(root)
    assert r.returncode == 0, r.stderr[-1500:]
    assert "ZEROGPU=0" in r.stdout


# --------------------------------------------------------------------------
# deploy_to_hf.sh
# --------------------------------------------------------------------------
def _git(cwd, *args):
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True,
                          check=True).stdout.strip()


@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
def test_deploy_script_never_touches_source_git(tmp_path):
    """#15: the script used to `rm -rf "$ROOT/.git"` on the research repo."""
    src = tmp_path / "proj"
    (src / "proteoform_analyzer" / "sub" / ".git").mkdir(parents=True)  # nested checkout
    (src / "proteoform_analyzer" / "__init__.py").write_text("")
    (src / "app.py").write_text("print('hi')\n")
    (src / "main.pdf").write_text("unpublished manuscript")
    (src / ".gitattributes").write_text("*.pt filter=lfs diff=lfs merge=lfs -text\n")
    shutil.copy2(REPO / "deploy_to_hf.sh", src / "deploy_to_hf.sh")
    _git(src, "init", "-q")
    _git(src, "-c", "user.email=t@t", "-c", "user.name=t", "add", "-A")
    _git(src, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "research history")
    _git(src, "branch", "keep-me")
    head = _git(src, "rev-parse", "HEAD")

    fakebin = tmp_path / "bin"
    fakebin.mkdir()
    for tool in ("huggingface-cli",):
        p = fakebin / tool
        p.write_text("#!/bin/sh\nexit 0\n")
        p.chmod(0o755)
    env = dict(os.environ, DRY_RUN="1", PATH=f"{fakebin}:{os.environ['PATH']}",
               GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t",
               GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@t")
    r = subprocess.run(["bash", str(src / "deploy_to_hf.sh"), "user/space"], cwd=src,
                       env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, (r.stdout[-800:], r.stderr[-800:])
    assert _git(src, "rev-parse", "HEAD") == head
    assert "keep-me" in _git(src, "branch")
    assert (src / "proteoform_analyzer" / "sub" / ".git").is_dir()
    assert "space" not in _git(src, "remote")


def _dockerignore_excludes(path: str) -> bool:
    """Evaluate .dockerignore for one root-level path (last matching rule wins)."""
    import fnmatch
    excluded = False
    for raw in (REPO / ".dockerignore").read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        neg = line.startswith("!")
        pat = line[1:] if neg else line
        pat = pat.strip("/")
        pats = [pat] + ([pat[3:]] if pat.startswith("**/") else [])
        if any(fnmatch.fnmatchcase(path, p) for p in pats):
            excluded = not neg
    return excluded


@pytest.mark.parametrize("name", ["requirements.txt", "pre-requirements.txt",
                                  "packages.txt", "app.py"])
def test_dockerignore_keeps_space_build_inputs(name):
    """The HF Space builder uses the repo as Docker context and bind-mounts
    requirements.txt / pre-requirements.txt / packages.txt from it; a
    default-deny .dockerignore that drops them fails the Space build with
    '"/requirements.txt": not found' (Space BUILD_ERROR, 2026-12-02)."""
    assert not _dockerignore_excludes(name)


def test_dockerignore_still_denies_manuscripts():
    assert _dockerignore_excludes("main.pdf")
    assert _dockerignore_excludes("submission")
