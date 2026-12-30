"""Check the submitted table order, the standalone export and PDF protection."""

import csv
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = "scripts/build_week8_paper.py"
PDFS = ["docs/W08_Working_Paper.pdf", "docs/W08_Capstone_Deck.pdf"]


@pytest.fixture()
def checkout(tmp_path):
    # A small clean checkout without vendor data, a network or an installed project.
    for name in [
        SCRIPT,
        "scripts/reproduce_headlines.py",
        "scripts/week8_figures.py",
        "configs/week3.yaml",
        "docs/W02_Data_Quality_Report.md",
        "docs/figures/W02_Feature_Coverage.png",
        "docs/paper/estimates.json",
        "docs/paper/ensemble_members.csv",
        "docs/results/monthly_comparisons.csv",
        "docs/results/hypotheses_comparison.csv",
        *PDFS,
    ]:
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    yield tmp_path
    for name in PDFS:
        assert (tmp_path / name).read_bytes() == (ROOT / name).read_bytes()


def run_script(base, *args, check=True):
    return subprocess.run(
        [sys.executable, "-B", str(base / SCRIPT), *args],
        cwd=base.parent,
        capture_output=True,
        text=True,
        check=check,
    )


def test_week8_paper_inputs(checkout):
    result = run_script(checkout, "--check")
    assert "PASS: all six comparisons" in result.stdout
    assert "PASS: checked 10 tables and both monthly return histories." in result.stdout
    assert not (checkout / "data").exists()


def test_paper_assets(checkout):
    run_script(checkout)
    out = checkout / "data/week8/paper"
    assert {f.name for f in out.iterdir()} == {
        f"table_{n:02}.csv" for n in range(1, 11)
    } | {f"figure_{n:02}.png" for n in range(1, 8)}
    for f in out.glob("*.png"):
        assert f.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

    def table(number):
        with (out / f"table_{number:02}.csv").open(
            newline="", encoding="utf-8-sig"
        ) as f:
            return list(csv.reader(f))

    assert table(2)[4][1:] == ["40835", "16043"]
    assert table(3)[-1] == ["Total", "68", "80"]
    assert table(5)[3] == ["2024-01-02", "2023-11-30", "65540", "477"]
    assert table(7)[2][3:] == ["10.39%", "-0.0330"]
    assert table(8)[2][3:] == ["12.39%", "-0.8977"]
    assert table(9)[-1][-1] == "0.4985"
    assert table(10)[3][-1] == "91.15%"
    assert not list(out.glob("*.pdf"))


def test_prevent_paper_overwrite(checkout):
    for pdf in PDFS:
        result = run_script(checkout, "--output", str(checkout / pdf), check=False)
        assert result.returncode != 0
    assert not (checkout / "data").exists()


def test_reject_incomplete_model_selections(checkout):
    path = checkout / "docs/paper/ensemble_members.csv"
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(lines[:-1]), encoding="utf-8")
    result = run_script(checkout, "--check", check=False)
    assert result.returncode != 0
    assert "Model selections" in result.stderr
