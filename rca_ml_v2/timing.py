"""One timing contract per campaign/process, including offline replay."""

import json


def select(long=False):
    global WIDTH, STEP, BASE, DURATION, RECOVERY, REFS
    WIDTH, STEP, BASE, DURATION, RECOVERY = (
        (20, 5, 120, 60, 30) if long else (4, 2, 60, 20, 8)
    )
    REFS = (BASE - WIDTH) // STEP + 1


def series(base):
    spec = json.loads((base / "series.json").read_text())
    select(spec["duration"] == 60)
    if (
        spec["window"],
        spec["step"],
        spec["baseline"],
        spec["duration"],
        spec["recovery"],
    ) != (
        WIDTH,
        STEP,
        BASE,
        DURATION,
        RECOVERY,
    ):
        raise ValueError("Несовместимая сетка времени")


select()
