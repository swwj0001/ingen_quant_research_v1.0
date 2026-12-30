"""Check the published comparisons in a checkout without the private data."""

import subprocess
import sys
from pathlib import Path


def test_headlines_from_clean_checkout(tmp_path: Path) -> None:
    script = Path(__file__).resolve().parents[1] / "scripts" / "reproduce_headlines.py"
    run = subprocess.run(
        [sys.executable, "-I", str(script)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Development (95 months)" in run.stdout
    assert "Holdout (33 months)" in run.stdout
    assert "IR difference +0.858034" in run.stdout
    assert "PASS: all six comparisons" in run.stdout
