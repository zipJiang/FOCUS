"""Copy a built Lean project to node-local disk before serving it.

Every REPL worker memory-maps Mathlib's compiled ``.olean`` files (~5 GB) and every
search reads its sources. Served from a shared filesystem, N nodes starting together
read N times that at once. Staging copies the project (and the REPL binary) to fast
local disk once per node; later starts only transfer what changed.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


def stage(project: Path, repl: Path, dest: Path) -> tuple[Path, Path]:
    """Mirror ``project`` and ``repl`` under ``dest``; return the staged paths.

    Uses ``rsync -a --delete`` when available (incremental), else a full copy. Lake
    records package paths relative to the project, so the copy works in place.
    """
    project, repl = project.resolve(), repl.resolve()
    if not (project / ".lake").is_dir():
        raise FileNotFoundError(f"{project} has no .lake directory; build it first")
    dest.mkdir(parents=True, exist_ok=True)
    staged_project = dest / project.name
    staged_repl = dest / "bin" / repl.name
    staged_repl.parent.mkdir(exist_ok=True)
    rsync = shutil.which("rsync")
    if rsync:
        subprocess.run(
            [rsync, "-a", "--delete", f"{project}/", f"{staged_project}/"], check=True
        )
        subprocess.run([rsync, "-a", str(repl), str(staged_repl)], check=True)
    else:
        shutil.copytree(project, staged_project, symlinks=True, dirs_exist_ok=True)
        shutil.copy2(repl, staged_repl)
    return staged_project, staged_repl


__all__ = ["stage"]
