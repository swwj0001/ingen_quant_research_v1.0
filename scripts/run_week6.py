import argparse
import os
from importlib import import_module


def main():
    parser = argparse.ArgumentParser(description="Week 6 development diagnostics")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--check", action="store_true", help="Verify inputs and the frozen split"
    )
    modes.add_argument(
        "--smoke",
        action="store_true",
        help="Explain the first and last development folds",
    )
    args = parser.parse_args()
    os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
    os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "true"
    from ingen_qr.week6.study import run

    with import_module("threadpoolctl").threadpool_limits(limits=1, user_api="blas"):
        run(smoke=args.smoke, check=args.check)


if __name__ == "__main__":
    main()
