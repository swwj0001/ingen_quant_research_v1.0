"""Rebuild from a portable development snapshot without opening the sealed data."""

import os
import shutil
from pathlib import Path

from ingen_qr.week4.common import read_json, write_json

from .paths import DEV, FINAL, REQUIRED, ROOT, W4, digest, hashes
from .reports import figures
from .run import run_development, verify_dev


def snapshot():
    verify_dev()
    dst = ROOT / "replay_inputs"
    files = [
        *REQUIRED,
        *(W4 / "incremental/rf_sentiment_change").glob("*/predictions.parquet"),
        *Path("data").glob("week6*/tables/h3_comparison.csv"),
        *Path("data").glob("week6*/tables/model_audit.csv"),
    ]
    if (FINAL / "complete.json").exists():
        files.extend(
            FINAL / f
            for f in ["rank_ic.csv", "robustness.csv", "returns.csv", "hypotheses.csv"]
        )
    files = [p for p in files if p.parts[0] == "data"]
    result = read_json(DEV / "complete.json")
    for p in files:
        (dst / p).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(p, dst / p)
    write_json(
        {"files": hashes(files), "trials": result["trials"]}, dst / "manifest.json"
    )
    print(f"Private snapshot: {dst}. Keep it out of Git.")


def reproduce():
    src = Path(os.getenv("W07_INPUTS", ROOT / "replay_inputs")).resolve()
    if not (src / "manifest.json").is_file():
        raise FileNotFoundError(
            "Set W07_INPUTS to the private Week 7 replay_inputs folder produced by the snapshot command."
        )
    spec = read_json(src / "manifest.json")
    for key, sha in spec["files"].items():
        p = Path(key)
        if (
            p.is_absolute()
            or ".." in p.parts
            or p.parts[0] != "data"
            or p.suffix not in {".csv", ".parquet"}
        ):
            raise ValueError("Invalid snapshot path.")
        source = src / p
        if not source.resolve().is_relative_to(src) or not p.resolve().is_relative_to(
            Path("data").resolve()
        ):
            raise ValueError("Invalid input location.")
        if hashes([source])[source.as_posix()] != sha:
            raise ValueError(f"Corrupt snapshot: {key}")
        if p.parts[:3] == FINAL.parts:
            continue
        if p.exists():
            if hashes([p])[key] != sha:
                raise FileExistsError(
                    f"Different local data: {key}. Use a clean checkout."
                )
        else:
            p.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, p)
    target = ROOT / "reproduced" / digest(spec)[:12]
    run_development("reproduce", target, replay_count=spec["trials"])
    if (FINAL / "returns.csv").as_posix() in spec["files"]:
        evaluation = target / "published_final"
        evaluation.mkdir(exist_ok=True)
        for name in ["rank_ic.csv", "returns.csv", "robustness.csv", "hypotheses.csv"]:
            shutil.copyfile(src / FINAL / name, evaluation / name)
        figures(evaluation)
