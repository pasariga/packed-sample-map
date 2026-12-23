"""Run NVIDIA's actual C++ index generation, bin producer, and CPU query via import shims."""

from argparse import ArgumentParser
from pathlib import Path
import sys
import types
import re
from tempfile import mkdtemp
import numpy as np
import torch
from packed_sample_map import Cache, Inconsistent


def plan(prefix, stem, sample, seq_length, extra, allow_partial=False):
    return Cache(prefix, stem, seq_length, extra, allow_partial, True).plan(sample)


def shim(name, **kwargs):
    m = types.ModuleType(name)
    m.__dict__.update(kwargs)
    sys.modules[name] = m


def load_native(up):
    global IndexedDataset, IndexedDatasetBuilder, GPTDataset, GPTDatasetConfig, Split
    # Shims only package bootstrap and services not used by dataset paths. The
    # fixture uses plain .npy (no pickle), normal file I/O and native classes.
    shim("megatron", __path__=[str(up / "megatron")])
    shim("megatron.core", __path__=[str(up / "megatron/core")])
    shim("megatron.core.utils", log_single_rank=lambda *_args, **_kw: None)
    shim("megatron.core.tokenizers", MegatronTokenizerBase=object)
    shim(
        "megatron.core.safe_globals",
        safe_numpy_load=lambda name, **kw: np.load(
            name, mmap_mode=kw.get("mmap_mode"), allow_pickle=False
        ),
    )
    from megatron.core.datasets.indexed_dataset import (
        IndexedDataset,
        IndexedDatasetBuilder,
    )
    from megatron.core.datasets.gpt_dataset import GPTDataset, GPTDatasetConfig
    from megatron.core.datasets.utils import Split


class ByteTokenizer:
    eod = 256
    pad = -1
    eos = 256
    vocab_size = 257
    unique_identifiers = {"fixture": "utf8 byte encoding"}
    special_tokens_dict = {"pad_token": -1, "eos_token": 256}


def prepare(prefix, paragraphs):
    producer = IndexedDatasetBuilder(str(prefix) + ".bin", dtype=np.uint16)
    for paragraph in paragraphs:
        words = re.findall(r"[^.!?]+[.!?]?", paragraph)
        parts = [list(w.encode()) for w in words if w.strip()]
        if not parts:
            continue
        parts[-1].append(256)
        producer.add_document(
            torch.tensor([x for w in parts for x in w]), list(map(len, parts))
        )
    producer.finalize(str(prefix) + ".idx")


def build(
    prefix,
    cache,
    extra,
    valid=False,
    samples=None,
    mmap_bin=False,
    seq_length=32,
    seed=3841,
    drop_last=None,
):
    dataset = IndexedDataset(str(prefix), multimodal=False, mmap=mmap_bin)
    ids = np.arange(len(dataset.sequence_lengths), dtype=np.int32)
    config = GPTDatasetConfig(
        random_seed=seed,
        sequence_length=seq_length,
        tokenizer=ByteTokenizer(),
        reset_attention_mask=False,
        reset_position_ids=False,
        eod_mask_loss=False,
        path_to_cache=str(cache),
        add_extra_token_to_sequence=extra,
        drop_last_partial_validation_sequence=(not valid)
        if drop_last is None
        else drop_last,
    )
    data = GPTDataset(
        dataset,
        str(prefix),
        ids,
        samples,
        Split.valid if valid else Split.train,
        config,
    )
    stems = list(cache.glob("*-description.txt"))
    assert len(stems) == 1, stems
    return data, str(stems[0]).removesuffix("-description.txt")


def verify(data, prefix, stem, extra, partial):
    probes = limit = padding = multi = edge = 0
    with open(str(prefix) + ".bin", "rb") as stream:
        for i in range(len(data)):
            proof = plan(prefix, stem, i, 32, extra, partial)
            ids, native_docs, native_lengths = (
                data._query_document_sample_shuffle_indices(i)
            )
            reconstructed = []
            for span in proof["spans"]:
                a, b = span["bin_bytes"]
                stream.seek(a)
                reconstructed.extend(
                    np.frombuffer(stream.read(b - a), dtype="<u2").tolist()
                )
            reconstructed.extend([data._pad_token_id] * proof["pad_count"])
            assert np.array_equal(ids, reconstructed), (i, ids, reconstructed)
            assert [s["sequence_id"] for s in proof["spans"]] == native_docs.tolist()
            assert [
                s["source_tokens"][1] - s["source_tokens"][0] for s in proof["spans"]
            ] == native_lengths
            multi += len(proof["spans"]) > 1
            padding += bool(proof["pad_count"])
            edge += any(s["source_tokens"][0] == 0 for s in proof["spans"])
            limit += sum(
                1
                for s in proof["spans"]
                if s["source_tokens"][1] == s["source_tokens"][0]
            )
            probes += len(ids)
    return {
        "samples": len(data),
        "training_token_positions": probes,
        "multi_sequence_samples": multi,
        "padded_samples": padding,
        "boundary_samples": edge,
        "zero_length_spans": limit,
    }


def boundary_tests(data_root):
    tiny = data_root / "tiny"
    writer = IndexedDatasetBuilder(str(tiny) + ".bin", dtype=np.uint16)
    for i, n in enumerate([4, 4, 4, 4, 5]):
        writer.add_document(torch.tensor([20 * i + j for j in range(n)]), [n])
    writer.finalize(str(tiny) + ".idx")
    for mmap in (False, True):
        modes = f"tiny-{mmap}"
        _, orig_stem = build(
            tiny,
            data_root / (modes + "-warm"),
            False,
            mmap_bin=mmap,
            seq_length=4,
            seed=0,
        )
        before = Path(orig_stem + "-sample_index.npy").read_bytes()
        warm, warm_stem = build(
            tiny,
            data_root / (modes + "-warm"),
            True,
            mmap_bin=mmap,
            seq_length=4,
            seed=0,
        )
        cold, cold_stem = build(
            tiny,
            data_root / (modes + "-cold"),
            True,
            mmap_bin=mmap,
            seq_length=4,
            seed=0,
        )
        assert (
            orig_stem == warm_stem
            and Path(warm_stem + "-sample_index.npy").read_bytes() == before
        )
        assert (
            Path(warm_stem + "-description.txt").read_bytes()
            == Path(cold_stem + "-description.txt").read_bytes()
        )
        print(
            "tiny clean differential",
            mmap,
            "counts",
            len(warm),
            len(cold),
            "warm-order",
            warm.document_index.tolist(),
        )
        caught = []
        mismatches = []
        for i in range(min(len(cold), len(warm))):
            c = cold[i]
            w = warm[i]
            try:
                plan(tiny, warm_stem, i, 4, True)
            except Inconsistent as e:
                caught.append(i)
                print("warm plan rejected", i, str(e))
            assert plan(tiny, cold_stem, i, 4, True)["status"] == "extent-ok"
            if not torch.equal(w["labels"], c["labels"]):
                mismatches.append(i)
                print(
                    "warm/cold first-party __getitem__ mismatch",
                    i,
                    "inputs equal",
                    torch.equal(w["tokens"], c["tokens"]),
                    "warm labels",
                    w["labels"].tolist(),
                    "cold labels",
                    c["labels"].tolist(),
                )
        assert set(mismatches).issubset(caught) and len(mismatches) >= 2, (
            caught,
            mismatches,
        )
    first, oldkey = build(
        tiny, data_root / "validation-warm", True, True, drop_last=True, seq_length=6
    )
    warm, oldkey2 = build(
        tiny, data_root / "validation-warm", True, True, drop_last=False, seq_length=6
    )
    cold, newkey = build(
        tiny, data_root / "validation-cold", True, True, drop_last=False, seq_length=6
    )
    print(
        "validation-tail difference",
        len(first),
        len(warm),
        len(cold),
        "same filenames",
        Path(oldkey2).name == Path(newkey).name,
    )
    assert len(first) == len(warm) == 3 and len(cold) == 4


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "upstream", type=Path, help="Pinned NVIDIA Megatron source checkout"
    )
    parser.add_argument(
        "--corpus", type=Path, help="Optional Project Gutenberg text 100 (Shakespeare)"
    )
    args = parser.parse_args()
    load_native(args.upstream.resolve())
    if args.corpus:
        paragraphs = re.split(
            chr(10) + r"\s*" + chr(10), args.corpus.read_text(encoding="utf8")
        )[31:61]
        assert len(paragraphs) == 30, "Gutenberg fixture slice changed"
    else:
        paragraphs = [
            "A test corpus. A multiple sequence document!",
            "A second test input. With a residual ending?",
            "A third and much longer training text than the others to cross thresholds precisely.",
        ] * 10
    data_root = Path(mkdtemp(prefix="packed-sample-native-"))
    print(
        "torch",
        torch.__version__,
        "numpy",
        np.__version__,
        "corpus supplied",
        bool(args.corpus),
    )
    prefix = data_root / "corpus"
    prepare(prefix, paragraphs)
    for i, (extra, partial) in enumerate(
        [(True, False), (False, False), (True, True), (False, True)]
    ):
        native, stem = build(prefix, data_root / f"cache-{i}", extra, partial)
        print(
            "native versus byte plan",
            extra,
            partial,
            verify(native, prefix, stem, extra, partial),
        )

    # Construct stale special-options cache against a fresh oracle using the exact
    # same native dataset and seed. Keep prior generation unchanged.
    native, stem = build(prefix, data_root / "ai-stale", False)
    stale, _ = build(prefix, data_root / "ai-stale", True)
    fresh, _ = build(prefix, data_root / "ai-fresh", True)
    mismatch = bad = 0
    for i in range(min(len(stale), len(fresh))):
        try:
            lhs = stale._query_document_sample_shuffle_indices(i)[0]
            rhs = fresh._query_document_sample_shuffle_indices(i)[0]
            mismatch += not np.array_equal(lhs, rhs)
        except (ValueError, IndexError, RuntimeError):
            bad += 1
    print("stale cache toggling extra", len(stale), len(fresh), mismatch, bad, stem)
    boundary_tests(data_root)


if __name__ == "__main__":
    main()
