"""Shared benchmark/profiling metadata utilities."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, Optional

import numpy as np
import scipy


def get_git_sha(project_root: Optional[Path] = None) -> str:
    """Return the current git SHA for metadata recording."""
    if project_root is None:
        project_root = Path(__file__).resolve().parents[2]

    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=project_root,
            text=True,
            capture_output=True,
            check=True,
        )
    except Exception:
        return "unknown"

    return result.stdout.strip()


def get_git_worktree_state(project_root: Optional[Path] = None) -> Dict[str, object]:
    """Describe whether the tree differs from the recorded commit.

    A ``git_sha`` alone is misleading provenance: a benchmark run from a
    modified working tree records the SHA of a commit that does not contain the
    code that ran, and cannot be reconstructed from it. This reports whether
    the tree was dirty and, if so, a hash of the diff plus the changed paths,
    so an archive is at least honest about being unreproducible.
    """
    if project_root is None:
        project_root = Path(__file__).resolve().parents[2]

    def _git(*args: str) -> Optional[str]:
        try:
            result = subprocess.run(
                ["git", *args],
                cwd=project_root,
                text=True,
                capture_output=True,
                check=True,
            )
        except Exception:
            return None
        return result.stdout

    status = _git("status", "--porcelain")
    if status is None:
        return {"dirty": None, "note": "git unavailable; provenance unknown"}

    changed = [line[3:].strip() for line in status.splitlines() if line.strip()]
    if not changed:
        return {"dirty": False}

    diff = _git("diff", "HEAD") or ""
    untracked = [line[3:].strip() for line in status.splitlines() if line.startswith("??")]
    return {
        "dirty": True,
        "changed_paths": sorted(changed),
        "untracked_paths": sorted(untracked),
        # Named for what it actually covers. ``git diff HEAD`` shows modifications
        # to *tracked* files only, so a tree dirty solely through untracked files
        # hashes an empty diff. The untracked paths are listed above, but their
        # contents are not hashed -- do not read this digest as identifying the
        # full working state.
        "tracked_diff_sha256": hashlib.sha256(diff.encode("utf-8")).hexdigest(),
        "note": (
            "This run did NOT come from the recorded commit: the working tree "
            "carried uncommitted changes. The SHA identifies the parent commit "
            "only. tracked_diff_sha256 covers modifications to tracked files; "
            "untracked file contents are not hashed, so an identical digest "
            "does not prove an identical tree. Re-run from a clean tree before "
            "treating these numbers as reproducible provenance."
        ),
    }


def _hardware_model() -> Optional[str]:
    """Best-effort hardware model, for telling similar machines apart."""
    probes = (
        ["sysctl", "-n", "hw.model"],  # macOS
        ["cat", "/sys/devices/virtual/dmi/id/product_name"],  # Linux
    )
    for probe in probes:
        try:
            result = subprocess.run(probe, text=True, capture_output=True, check=True)
        except Exception:
            continue
        model = result.stdout.strip()
        if model:
            return model
    return None


def _optional_module_version(module_name: str) -> Optional[str]:
    """Return module version if import succeeds, else None."""
    try:
        module = __import__(module_name)
    except Exception:
        return None
    return getattr(module, "__version__", None)


def collect_environment_metadata(
    project_root: Optional[Path] = None,
    extra_env_keys: Optional[Iterable[str]] = None,
) -> Dict[str, object]:
    """Collect standard machine/environment metadata for benchmark artifacts."""
    keys = ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_DISABLE_JIT"]
    if extra_env_keys is not None:
        keys.extend(list(extra_env_keys))

    unique_keys = sorted(set(keys))
    selected_environment = {key: os.getenv(key, "") for key in unique_keys}

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_sha": get_git_sha(project_root=project_root),
        "git_worktree": get_git_worktree_state(project_root=project_root),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "numba": _optional_module_version("numba"),
        # Benchmark-critical comparison libraries. photutils is the tool every
        # speed claim is measured against and astropy is what it is built on;
        # a version change there moves the ratio without touching anything
        # recorded above.
        "photutils": _optional_module_version("photutils"),
        "astropy": _optional_module_version("astropy"),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        # Hardware model, which distinguishes two machines reporting the same
        # platform string. ``node_sha256`` is a digest rather than the hostname
        # itself: it separates machines without publishing whose they are.
        "machine_model": _hardware_model(),
        "node_sha256": hashlib.sha256(platform.node().encode("utf-8")).hexdigest()[:16],
        "environment_variables": selected_environment,
    }


def load_snapshot() -> Dict[str, object]:
    """Load average and the eight busiest processes, for judging whether a timing was disturbed.

    Only each command's base name is kept, which names a job without recording
    where it lives. The same fields as ``run_draft_timings._load_snapshot``.
    """
    snapshot: Dict[str, object] = {
        "time": datetime.now().astimezone().isoformat(timespec="seconds"),
        "load_average_1_5_15_min": [round(value, 2) for value in os.getloadavg()],
    }
    try:
        listing = subprocess.run(
            ["ps", "-Ao", "pcpu=,etime=,comm=", "-r"], capture_output=True, text=True, check=True
        ).stdout.splitlines()
        busiest = []
        for line in listing[:8]:
            parts = line.split(None, 2)
            if len(parts) == 3:
                busiest.append({"pcpu": float(parts[0]), "elapsed": parts[1], "command": Path(parts[2]).name})
        snapshot["busiest_processes"] = busiest
    except (OSError, subprocess.CalledProcessError, ValueError):
        snapshot["busiest_processes"] = None
    return snapshot


def package_provenance(project_root: Optional[Path] = None, script_paths: Iterable[str] = ()) -> Dict[str, object]:
    """Which isoster ran, from which commits, on which machine and day.

    ``package_commit`` is the last commit on the first-parent history of HEAD
    that changed ``isoster/``; on a branch whose package is frozen at a merge it
    names that merge. ``package_dirty`` and ``scripts_dirty`` say whether the
    package or the listed script paths differed from HEAD when this was called.
    """
    import isoster

    if project_root is None:
        project_root = Path(__file__).resolve().parents[2]

    def _git(*args: str) -> Optional[str]:
        try:
            result = subprocess.run(["git", *args], cwd=project_root, text=True, capture_output=True, check=True)
        except Exception:
            return None
        return result.stdout.strip()

    isoster_file = Path(isoster.__file__).resolve()
    try:
        isoster_file_text = str(isoster_file.relative_to(project_root))
    except ValueError:
        isoster_file_text = str(isoster_file)
    scripts = list(script_paths)
    return {
        "isoster_version": isoster.__version__,
        "isoster_file": isoster_file_text,
        "git_head": _git("rev-parse", "--short", "HEAD"),
        "package_commit": _git("log", "-1", "--first-parent", "--format=%h", "HEAD", "--", "isoster/"),
        "package_dirty": bool(_git("status", "--porcelain", "--", "isoster/")),
        "scripts_dirty": bool(_git("status", "--porcelain", "--", *scripts)) if scripts else None,
        "date": datetime.now().astimezone().date().isoformat(),
        "machine_model": _hardware_model(),
        "cpu_count": os.cpu_count(),
    }


def write_json(path: Path, payload: Dict[str, object]) -> None:
    """Write JSON payload with deterministic key ordering."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file_pointer:
        json.dump(payload, file_pointer, indent=2, sort_keys=True)
