"""Create a new local proof-of-concept text index and two sample plans."""

from argparse import ArgumentParser
import json
from pathlib import Path
import struct

import numpy as np


def make(folder):
    folder.mkdir(exist_ok=False, parents=True)
    prefix = folder.resolve() / "corpus"
    # Three original sequences [10,11], [20,21,22], [30,31].
    Path(f"{prefix}.bin").write_bytes(
        np.asarray([10, 11, 20, 21, 22, 30, 31], dtype="<u2").tobytes()
    )
    Path(f"{prefix}.idx").write_bytes(
        struct.pack("<9sQBQQ", b"MMIDIDX\0\0", 1, 8, 3, 3)
        + struct.pack("<3i3q3q", 2, 3, 2, 0, 4, 10, 0, 1, 3)
    )
    for name, shuffle in [("first", (1, 0)), ("second", (0, 1))]:
        stem = folder / name
        Path(f"{stem}-description.txt").write_text(
            json.dumps(
                {
                    "class": "GPTDataset",
                    "dataset_path": str(prefix),
                    "index_split": "train",
                    "sequence_length": 3,
                }
            ),
            encoding="utf8",
        )
        for key, array in {
            "document": [2, 0, 1],
            "sample": [[0, 0], [1, 1], [2, 2]],
            "shuffle": shuffle,
        }.items():
            np.save(
                f"{stem}-{key}_index.npy",
                np.asarray(array, dtype="<i4"),
                allow_pickle=False,
            )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("new_directory", type=Path)
    make(p.parse_args().new_directory)
