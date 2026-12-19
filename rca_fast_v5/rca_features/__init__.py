"""Offline extended features for rca_6h."""

import csv
from pathlib import Path
from .schema import SERVICES, SPLITS
from .prepare import model_input, step, pack


def samples(folder, split="train", profile="extended"):
    """Yield (input, target_index). All metadata stays in index.csv."""
    import numpy as np

    if split not in SPLITS:
        raise ValueError(f"Неизвестная выборка {split}")
    folder = Path(folder)
    with (folder / "index.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["split"] == split:
                with np.load(folder / row["file"], allow_pickle=False) as archive:
                    data = {k: archive[k] for k in archive.files}
                yield model_input(data, profile), int(row["target"])


from .fusion import examples as examples
