#!/usr/bin/env python3
from pathlib import Path
import sys, os

if __name__ == "__main__":
    os.umask(0o077)
    if len(sys.argv) < 2:
        sys.exit(
            "plan | check | calibrate | collect [--quick] | status | restore | merge | build | fine | audit | evaluate"
        )
    if sys.argv[1] == "fine":
        os.execv(
            sys.executable,
            [sys.executable, str(Path(__file__).resolve().parent / "fine.py"), *sys.argv[2:]],
        )
    if sys.argv[1] == "merge":
        os.execv(
            sys.executable,
            [
                sys.executable,
                str(Path(__file__).resolve().parent / "rca_6h/merge_lanes.py"),
                *sys.argv[2:],
            ],
        )
    if sys.argv[1] in ("audit", "evaluate"):
        from rca_bench.__main__ import main

        sys.exit(main(sys.argv[2:] + (["--audit-only"] if sys.argv[1] == "audit" else [])))
    os.execv(
        sys.executable,
        [sys.executable, str(Path(__file__).resolve().parent / "rca_6h/run.py"), *sys.argv[1:]],
    )
