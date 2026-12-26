from pathlib import Path
import sys, os

if __name__ == "__main__":
    os.umask(0o077)
    if len(sys.argv) < 2:
        sys.exit(
            "plan | check | calibrate | collect [--quick] | status | restore | merge | build"
        )
    if sys.argv[1] == "merge":
        os.execv(
            sys.executable,
            [
                sys.executable,
                str(Path(__file__).resolve().parent / "engine/merge_lanes.py"),
                *sys.argv[2:],
            ],
        )
    os.execv(
        sys.executable,
        [
            sys.executable,
            str(Path(__file__).resolve().parent / "engine/run.py"),
            *sys.argv[1:],
        ],
    )
