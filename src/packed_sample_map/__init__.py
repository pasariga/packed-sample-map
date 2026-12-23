"""Trace packed Megatron GPT text sample byte ranges without reading token payloads."""

from argparse import ArgumentParser
from bisect import bisect_right
import json
from pathlib import Path
import struct

import numpy as np


class Inconsistent(ValueError):
    pass


def load_np(stem, suffix, ndim):
    src = Path(f"{stem}-{suffix}_index.npy")
    if not src.is_file():
        raise Inconsistent(f"missing or non-regular {suffix} cache")
    a = np.load(src, mmap_mode="r", allow_pickle=False)
    if (
        not isinstance(a, np.memmap)
        or a.ndim != ndim
        or a.dtype.kind not in "iu"
        or a.dtype.itemsize not in (4, 8)
    ):
        raise Inconsistent(f"unsupported {suffix} array type or dimensions")
    return a


def read_metadata(prefix):
    bin_path = Path(f"{prefix}.bin")
    if not bin_path.is_file():
        raise Inconsistent("missing or non-regular .bin")
    idx_path = Path(f"{prefix}.idx")
    if not idx_path.is_file():
        raise Inconsistent("missing or non-regular .idx")
    with idx_path.open("rb") as f:
        magic, version, code, count, docs = struct.unpack("<9sQBQQ", f.read(34))
        if magic != b"MMIDIDX\0\0" or version != 1:
            raise Inconsistent("unsupported .idx format")
        width = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 8: 2}.get(code)
        if not width:
            raise Inconsistent("not a supported integral token encoding")
        if count == 0 or docs <= 1:
            raise Inconsistent("empty index")
        if f.seek(0, 2) != 34 + 12 * count + 8 * docs:
            raise Inconsistent("incorrect .idx length or unsupported multimodal tail")
        mmap = np.memmap(f, mode="r", dtype="u1")
    lengths = np.ndarray((count,), dtype="<i4", buffer=mmap, offset=34)
    pointers = np.ndarray((count,), dtype="<i8", buffer=mmap, offset=34 + 4 * count)
    documents = np.ndarray((docs,), dtype="<i8", buffer=mmap, offset=34 + 12 * count)
    if documents[0] != 0 or documents[-1] != count:
        raise Inconsistent("invalid source-document endpoints")
    return lengths, pointers, documents, width, bin_path.stat().st_size


class Cache:
    """Memory-map matching local metadata once; don't open the binary payload."""

    def __init__(
        self, prefix, stem, seq_length, extra, allow_partial=False, verify_index=False
    ):
        desc_path = Path(f"{stem}-description.txt")
        if not desc_path.is_file() or desc_path.stat().st_size > (1 << 20):
            raise Inconsistent("missing, non-regular or oversized cache description")
        desc = json.loads(desc_path.read_text(encoding="utf8"))
        if desc.get("class") != "GPTDataset":
            raise Inconsistent("only GPTDataset caches supported")
        if (
            not desc.get("dataset_path")
            or Path(desc["dataset_path"]).resolve() != Path(prefix).resolve()
        ):
            raise Inconsistent("source prefix differs from cache description")
        if seq_length <= 0 or seq_length != desc.get("sequence_length"):
            raise Inconsistent("sequence length differs from cache description")
        if allow_partial and desc.get("index_split") != "valid":
            raise Inconsistent("only validation cache may have trailing pad")
        self.lengths, self.pointers, self.documents, self.width, self.total = (
            read_metadata(prefix)
        )
        self.order = load_np(stem, "document", 1)
        self.boundaries = load_np(stem, "sample", 2)
        self.shuffle = load_np(stem, "shuffle", 1)
        if self.boundaries.shape != (len(self.shuffle) + 1, 2):
            raise Inconsistent("unexpected cache array cardinality")
        self.seq_length = seq_length
        self.extra = extra
        self.allow_partial = allow_partial
        self.verified_index = verify_index
        if verify_index:
            self.check_idx()

    def check_idx(self):
        """Check whole .idx structure in bounded chunks; not whole sample cache."""
        if self.pointers[0] != 0 or self.total % self.width:
            raise Inconsistent("invalid first pointer or .bin size alignment")
        block = 1 << 16
        for a in range(0, len(self.lengths), block):
            b = min(a + block, len(self.lengths))
            lengths = self.lengths[a:b].astype(np.int64)
            ptr = self.pointers[a:b]
            if np.any((ptr < 0) | (ptr > self.total)) or np.any(lengths < 0):
                raise Inconsistent(
                    f"invalid sequence lengths or byte pointers in .idx rows {a}:{b}"
                )
            span = lengths * self.width
            if np.any(span > self.total - ptr):
                raise Inconsistent(f"sequence extent exceeds .bin in .idx rows {a}:{b}")
            stop = ptr + span
            n = min(b, len(self.lengths) - 1)
            if np.any(stop[: n - a] != self.pointers[a + 1 : n + 1]):
                raise Inconsistent(f".idx sequence byte discontiguity in rows {a}:{b}")
            if b == len(self.lengths) and stop[-1] != self.total:
                raise Inconsistent("unaccounted bytes at end of .bin")
        for a in range(0, len(self.documents) - 1, block):
            b = min(a + block, len(self.documents) - 1)
            if np.any(self.documents[a:b] > self.documents[a + 1 : b + 1]):
                raise Inconsistent(
                    f"nonmonotonic source-document boundaries in .idx rows {a}:{b}"
                )

    def plan(self, sample):
        lengths, pointers, documents, width, total = (
            self.lengths,
            self.pointers,
            self.documents,
            self.width,
            self.total,
        )
        order, boundaries, shuffle = self.order, self.boundaries, self.shuffle
        seq_length, extra, allow_partial = (
            self.seq_length,
            self.extra,
            self.allow_partial,
        )
        if sample < 0 or sample >= len(shuffle):
            raise Inconsistent("requested sample outside the domain")
        packed = int(shuffle[sample])
        if packed < 0 or packed >= len(shuffle):
            raise Inconsistent("shuffle does not identify a sample")
        (b, first), (e, last) = [
            tuple(map(int, r)) for r in boundaries[packed : packed + 2]
        ]
        if not 0 <= b <= e < len(order) or min(first, last) < 0:
            raise Inconsistent("invalid packed-document boundaries")
        if e - b >= 4096:
            raise Inconsistent("document span exceeds local plan budget")
        spans = []
        got = 0
        for p in range(b, e + 1):
            s = int(order[p])
            if not 0 <= s < len(lengths):
                raise Inconsistent(
                    f"packed document slot {p} contains invalid original sequence {s}"
                )
            size = int(lengths[s])
            lo = first if p == b else 0
            hi = last + int(extra) if p == e else size
            if not 0 <= lo <= hi <= size:
                raise Inconsistent(
                    f"slot {p}/sequence {s} token slice {lo}:{hi} outside length {size}"
                )
            start = int(pointers[s])
            if start % width or start < 0 or (s == 0 and start != 0):
                raise Inconsistent(f"invalid byte pointer for sequence {s}")
            if s and start != int(pointers[s - 1]) + int(lengths[s - 1]) * width:
                raise Inconsistent(f"byte discontinuity before sequence {s}")
            if s + 1 < len(lengths) and start + size * width != int(pointers[s + 1]):
                raise Inconsistent(f"byte discontinuity after sequence {s}")
            a, z = start + width * lo, start + width * hi
            if z > total:
                raise Inconsistent(
                    f".bin ends at byte {total}; sequence {s} requests bytes {a}:{z}"
                )
            document = bisect_right(documents, s) - 1
            if document < 0 or not int(documents[document]) <= s < int(
                documents[document + 1]
            ):
                raise Inconsistent(f"no source document boundary for sequence {s}")
            spans.append(
                {
                    "sequence_id": s,
                    "source_document_id": document,
                    "document_slot": p,
                    "source_tokens": [lo, hi],
                    "bin_bytes": [a, z],
                    "packed_tokens": [got, got + hi - lo],
                }
            )
            got += hi - lo
        expected = seq_length + int(extra)
        if got != expected and not (
            allow_partial and packed == len(shuffle) - 1 and 0 <= got < expected
        ):
            raise Inconsistent(
                f"cache produces {got} pre-padding tokens, expected {expected}"
            )
        return {
            "schema": 1,
            "status": "extent-ok",
            "input_sample": sample,
            "unshuffled_sample": packed,
            "token_itemsize": width,
            "bin_bytes_total": total,
            "source_token_count": got,
            "pad_count": expected - got,
            "spans": spans,
            "source_index_scope": "full-structure"
            if self.verified_index
            else "local-selected-sequences",
            "source_document_ids_assume_monotonic_index": not self.verified_index,
            "cache_provenance": "unverified",
            "does_not_prove": "payload identity, tokenizer provenance, cache generation identity, or actual training batch consumption",
        }


def parse_ids(expr):
    ids = []
    for v in expr.split(","):
        v = v.split(":")
        if len(v) == 1:
            ids.append(int(v[0]))
        elif len(v) == 2:
            lo, hi = map(int, v)
            if not lo < hi or hi - lo > 4096 - len(ids):
                raise Inconsistent("invalid range or request exceeds 4096 samples")
            ids.extend(range(lo, hi))
        else:
            raise Inconsistent("expected sample ID or half-open range start:stop")
        if len(ids) > 4096:
            raise Inconsistent("request exceeds 4096 samples")
    return ids


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("prefix")
    p.add_argument("cache_stem")
    p.add_argument(
        "samples", help="comma-separated IDs and/or half-open ranges start:stop"
    )
    p.add_argument("--seq-length", required=True, type=int)
    p.add_argument("--extra-token", required=True, choices=("yes", "no"))
    p.add_argument("--allow-partial-validation", action="store_true")
    p.add_argument(
        "--verify-source-index",
        action="store_true",
        help="validate whole .idx structure; still no payload read",
    )
    p.add_argument(
        "--compare-cache-stem",
        help="compare source byte plans against another cache for the same prefix/options",
    )
    a = p.parse_args()
    try:
        ids = parse_ids(a.samples)
        cache = Cache(
            a.prefix,
            a.cache_stem,
            a.seq_length,
            a.extra_token == "yes",
            a.allow_partial_validation,
            a.verify_source_index,
        )
        comparison = (
            Cache(
                a.prefix,
                a.compare_cache_stem,
                a.seq_length,
                a.extra_token == "yes",
                a.allow_partial_validation,
                False,
            )
            if a.compare_cache_stem
            else None
        )
    except (
        OSError,
        ValueError,
        TypeError,
        struct.error,
        AttributeError,
        OverflowError,
    ) as e:
        print(
            json.dumps(
                {
                    "schema": 1,
                    "status": "cannot-prove",
                    "cache_provenance": "unverified",
                    "reason": (e.strerror or type(e).__name__)
                    if isinstance(e, OSError)
                    else str(e),
                    "samples": [],
                }
            )
        )
        return 2
    rows = []
    remaining_spans = 50_000

    def row_for(cache, i):
        try:
            return cache.plan(i)
        except (OSError, ValueError, TypeError, struct.error) as e:
            return {"input_sample": i, "status": "cannot-prove", "reason": str(e)}

    def byte_plan(row):
        out = []
        for span in row["spans"]:
            a, b = span["bin_bytes"]
            if a == b:
                continue
            if out and out[-1][1] == a:
                out[-1] = (out[-1][0], b)
            else:
                out.append((a, b))
        return out, row["pad_count"]

    for i in ids:
        row = row_for(cache, i)
        remaining_spans -= len(row.get("spans", ()))
        if comparison is not None:
            other = row_for(comparison, i)
            remaining_spans -= len(other.get("spans", ()))
            comparable = other["status"] == row["status"] == "extent-ok"
            row = {
                "input_sample": i,
                "status": (
                    "same-plan"
                    if byte_plan(row) == byte_plan(other)
                    else "different-plan"
                )
                if comparable
                else "cannot-prove",
                "primary": row,
                "comparison": other,
            }
        if remaining_spans < 0:
            rows.append(
                {
                    "input_sample": i,
                    "status": "cannot-prove",
                    "reason": "output span budget reached; remaining samples not examined",
                }
            )
            break
        rows.append(row)
    statuses = {r["status"] for r in rows}
    if "cannot-prove" in statuses:
        status = "cannot-prove"
    elif comparison is not None:
        status = "different-plan" if "different-plan" in statuses else "same-plan"
    else:
        status = "extent-ok"
    print(
        json.dumps(
            {
                "schema": 1,
                "status": status,
                "cache_provenance": "unverified",
                "samples": rows,
            },
            indent=2,
        )
    )
    return {"extent-ok": 0, "same-plan": 0, "different-plan": 1, "cannot-prove": 2}[
        status
    ]
