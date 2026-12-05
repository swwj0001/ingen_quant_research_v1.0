"""Run Week 5 research portfolios on the sealed development period."""

import argparse
from pathlib import Path

from ingen_qr.week5 import CONFIG, run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument(
        "--sic-snapshot", type=Path, help="Existing Week 3 SIC parquet."
    )
    parser.add_argument(
        "--test-log", type=Path, help="Output of the passing repository checks."
    )
    parser.add_argument(
        "--smoke", action="store_true", help="Run the 2016 portfolio slice."
    )
    parser.add_argument(
        "--share-fix",
        action="store_true",
        help="Use the saved corrected core forecasts and frozen thematic scores.",
    )
    args = parser.parse_args()
    run(args.config, args.smoke, args.sic_snapshot, args.test_log, args.share_fix)


if __name__ == "__main__":
    main()
