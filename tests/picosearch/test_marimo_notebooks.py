"""Smoke tests for marimo notebook examples."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]


def test_batch_queries_notebook_executes(tmp_path: Path) -> None:
    """Execute the batch-queries marimo notebook through HTML export.

    Parameters
    ----------
    tmp_path : Path
        Temporary directory provided by pytest for export output.
    """
    notebook_path = WORKSPACE_ROOT / "notebooks" / "02_batch_queries.py"
    output_path = tmp_path / "02_batch_queries.html"

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "marimo",
            "export",
            "html",
            str(notebook_path),
            "--output",
            str(output_path),
        ],
        capture_output=True,
        check=False,
        cwd=WORKSPACE_ROOT,
        text=True,
        timeout=300,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert output_path.exists()
