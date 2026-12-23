# Packed Sample Map

Explain where a local NVIDIA Megatron Core `GPTDataset` sample points **without opening the token payload**. Given a shuffled sample ID, follow the saved packing cache to a sequence ID, a token interval in that source sequence, and a byte interval in the local `.bin`. This is useful when working from a sample ID or checking two interpretations of the same local data in a postmortem.

The tool is experimental. It does not say what a live training rank consumed, decode tokens, infer original text file/row, rebuild a cache, or replace Megatron.

## Run the demo

Install with Python 3.10+ from the project directory. The command needs NumPy; it does not import PyTorch, Megatron, CUDA, or a tokenizer.

```sh
python -m pip install .
python examples/demo.py demo
packed-sample-map demo/corpus demo/first 1 --seq-length 3 --extra-token yes
packed-sample-map demo/corpus demo/first 0:2 --seq-length 3 --extra-token yes \
  --verify-source-index --compare-cache-stem demo/second
```

In the first command, shuffled sample 1 maps to packed sample 0. It reads bytes `[10,14)` from sequence 2 and bytes `[0,4)` from sequence 0, in that order. The second command compares both requested sample IDs across two caches for the same source and reports different plans. Equal plans only mean the normalized byte intervals and padding count agree; they do not compare pooled datasets, labels, file contents, or training trajectories.

### Run on your cache

1. Supply the prefix that has both a local `.idx` (little-endian MMIDIDX v1 integral token types) and `.bin`. Use a quiet, consistent snapshot.
2. Supply one cache stem, e.g. `/data/cache/abc-GPTDataset-train`. This needs the matching `-description.txt`, `-document_index.npy`, `-sample_index.npy`, and `-shuffle_index.npy`. The prefix and sequence length must match that description.
3. Identify the **index passed to the GPTDataset**, not an iteration, microbatch, or rank number. Accepts individual and half-open ranges like `12,20:31`. Explicitly pass the run's sequence length and whether it draws an extra next-token target. Pass `--allow-partial-validation` only when trailing padding applies in the original validation configuration.

Exit code 0 means extent checks passed, or requested cache comparisons agree. Code 1 means at least one compared plan differs and none were unknown. Code 2 means one or more plans cannot be proven. The independent JSON field `cache_provenance: unverified` applies to all verdicts, including `same-plan`: the tool has no attestation tying cache arrays, source data, and real training-run configuration together. Check per-sample statuses for mixed batches. Coordinates and offsets are zero-based, right edge excluded. A packed “document slot” in the Megatron cache can be a **sequence**, not an original document. Source-document IDs are conditional on monotonic file boundaries in selective mode. `--verify-source-index` checks that condition and all `.idx` sequence byte extents in bounded chunks. It still checks the **requested** packing/shuffle entries, not the entire cache or shuffle permutation.

Known limitations: only local unblended GPT text inputs and saved numeric caches; no pickle, SFT/varlen/FIM, alternate formats, cloud paths, active writers, rank/sample-ID reconstruction, or artifact generation/identity validation. An in-bounds but stale combination of cache and files can be wrong without reporting an extent error. A slice beyond a declared sequence can still return bytes (or even the expected token by coincidence). Do not infer corruption or changed training results solely from the diagnostic. Per call there are bounded sample and emitted-span budgets.

## Independent validation

The [Megatron data-loading guide](https://github.com/NVIDIA/Megatron-LM/blob/01032b7f66de979b9c17cbc731c82ce804c4cab0/docs/user-guide/data-loading.md) describes the packing and [offline cache preparation](https://github.com/NVIDIA/Megatron-LM/pull/4080). The latter builds caches; it does not report source-byte witnesses for selected IDs. [RETURNN's MMIDIDX loader](https://returnn.readthedocs.io/en/latest/api/datasets.megatron.html) reads corpus sequences; it explicitly does not implement Megatron's GPT packing and sampling. Native `GPTDataset` remains the baseline for loaded values. BigScience's [training notes](https://github.com/bigscience-workshop/bigscience/blob/master/train/tr8-104B-wide/chronicles.md) show why it can be useful to inspect a sample range after a loss spike.

We checked 1,210 samples and 39,325 packed positions against NVIDIA's original builder, compiled C++ cache indexing, and CPU data loader at [revision 01032b7](https://github.com/NVIDIA/Megatron-LM/tree/01032b7f66de979b9c17cbc731c82ce804c4cab0) using a local slice of Project Gutenberg's Shakespeare text encoded as byte tokens. The harness replaced unrelated package bootstrap services, not the builder, cache generator, or data query; numbers are positions checked, not model throughput or training. No upstream implementation or downloaded corpus is included here. The [optional synthetic native replay](examples/NATIVE.md) exercises the original CPU loader in a fresh directory, alongside the standard NumPy-only demo above. No GPU training, distributed consumption, or external adoption was verified.

MIT. Developed and tested with AI assistance.
