import json
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np
import pytest

from packed_sample_map import Cache, Inconsistent, parse_ids


def source(tmp, docs=(0, 1, 3)):
    prefix = tmp / "samples"
    tokens = [12, 13, 39, 40, 41, 94, 95]
    Path(str(prefix) + ".bin").write_bytes(np.array(tokens, dtype="<u2").tobytes())
    Path(str(prefix) + ".idx").write_bytes(
        struct.pack("<9sQBQQ", b"MMIDIDX\0\0", 1, 8, 3, len(docs))
        + np.array([2, 3, 2], dtype="<i4").tobytes()
        + np.array([0, 4, 10], dtype="<i8").tobytes()
        + np.array(docs, dtype="<i8").tobytes()
    )
    return prefix


def cache(
    prefix,
    stem,
    order=(2, 0, 1),
    boundary=((0, 0), (1, 1), (2, 2)),
    shuffle=(1, 0),
    split="train",
):
    Path(str(stem) + "-description.txt").write_text(
        json.dumps(
            {
                "class": "GPTDataset",
                "dataset_path": str(prefix),
                "sequence_length": 3,
                "index_split": split,
            }
        )
    )
    for n, a in {"document": order, "sample": boundary, "shuffle": shuffle}.items():
        np.save(str(stem) + f"-{n}_index.npy", np.array(a, dtype="<i4"))
    return stem


def cli(prefix, stem, ids, *args):
    cp = subprocess.run(
        [
            sys.executable,
            "-m",
            "packed_sample_map",
            str(prefix),
            str(stem),
            str(ids),
            "--seq-length",
            "3",
            "--extra-token",
            "yes",
            *args,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    return cp.returncode, json.loads(cp.stdout)


def test_packed_plans(tmp_path):
    p = source(tmp_path)
    k = cache(p, tmp_path / "cache")
    code, result = cli(p, k, "0:2", "--verify-source-index")
    assert code == 0
    assert result["cache_provenance"] == "unverified"
    a, b = result["samples"]
    assert a["unshuffled_sample"] == 1 and b["unshuffled_sample"] == 0
    assert [s["bin_bytes"] for s in a["spans"]] == [[2, 4], [4, 10]]
    assert [s["bin_bytes"] for s in b["spans"]] == [[10, 14], [0, 4]]
    assert [s["source_document_id"] for s in b["spans"]] == [1, 0]
    assert a["source_index_scope"] == "full-structure"


def test_different_and_equal_plans(tmp_path):
    p = source(tmp_path)
    a = cache(p, tmp_path / "a")
    b = cache(p, tmp_path / "b", shuffle=(0, 1))
    assert cli(p, a, 0, "--compare-cache-stem", str(a))[1]["status"] == "same-plan"
    rc, res = cli(p, a, "0:2", "--compare-cache-stem", str(b))
    assert rc == 1 and all(r["status"] == "different-plan" for r in res["samples"])


def test_catches_native_boundary_geometry(tmp_path):
    p = source(tmp_path)
    c = cache(
        p, tmp_path / "cache", order=(1,), boundary=((0, 0), (0, 3)), shuffle=(0,)
    )
    rc, r = cli(p, c, 0)
    assert rc == 2 and "token slice 0:4 outside length 3" in r["samples"][0]["reason"]


def test_partial_validation_only_explicit(tmp_path):
    p = source(tmp_path)
    c = cache(
        p,
        tmp_path / "cache",
        order=(1,),
        boundary=((0, 0), (0, 2)),
        shuffle=(0,),
        split="valid",
    )
    assert cli(p, c, 0)[0] == 2
    rc, r = cli(p, c, 0, "--allow-partial-validation")
    assert rc == 0 and r["samples"][0]["pad_count"] == 1


def test_selected_extent_and_unrelated_source_failure(tmp_path):
    p = source(tmp_path)
    c = cache(p, tmp_path / "cache")
    path = Path(str(p) + ".bin")
    path.write_bytes(path.read_bytes()[:-1])
    rc, r = cli(p, c, "0,1")
    assert rc == 2 and r["samples"][0]["status"] == "extent-ok"
    assert "requests bytes" in r["samples"][1]["reason"]
    assert ".bin size alignment" in cli(p, c, 0, "--verify-source-index")[1]["reason"]


def test_nonmonotonic_document_index(tmp_path):
    p = source(tmp_path, docs=(0, 2, 3, 1, 3))
    c = cache(p, tmp_path / "cache")
    assert "nonmonotonic" in cli(p, c, 0, "--verify-source-index")[1]["reason"]
    # With selective validation, an accepted document ID is explicitly conditional.
    row = Cache(p, c, 3, True).plan(0)
    assert row["source_document_ids_assume_monotonic_index"]


def test_payload_is_not_opened(tmp_path, monkeypatch):
    p = source(tmp_path)
    c = cache(p, tmp_path / "cache")
    import builtins

    saved_builtin = builtins.open
    saved_path = Path.open

    def wrap(fn):
        def wrapped(file, *args, **kwargs):
            if str(file).endswith(".bin"):
                raise AssertionError("opened binary token payload")
            return fn(file, *args, **kwargs)

        return wrapped

    monkeypatch.setattr(builtins, "open", wrap(saved_builtin))
    monkeypatch.setattr(Path, "open", wrap(saved_path))
    assert Cache(p, c, 3, True, verify_index=True).plan(0)["status"] == "extent-ok"


def test_no_pickle(tmp_path):
    p = source(tmp_path)
    c = cache(p, tmp_path / "cache")
    np.save(str(c) + "-shuffle_index.npy", np.array([object()], dtype=object))
    assert cli(p, c, 0)[0] == 2


@pytest.mark.parametrize("value", [":2", "3:1", "0:5000", "1:2:3"])
def test_malformed_ranges(value):
    with pytest.raises((ValueError, Inconsistent)):
        parse_ids(value)
