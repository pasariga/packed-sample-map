# Optional native CPU differential

The main [demo](../README.md#run-the-demo) is NumPy-only. This developer test adds CPU PyTorch and pybind11, compiles NVIDIA's helper, and separately runs the original text producer and original CPU consumer. No GPU or model training is needed. On an equipped machine the replay itself takes seconds; downloading PyTorch, compiling the helper, and installing the dependencies take longer.

From this checkout on Linux with a C++ compiler and Python development headers:

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install . pybind11
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch
git init ../native-megatron
git -C ../native-megatron fetch --depth 1 \
  https://github.com/NVIDIA/Megatron-LM.git 01032b7f66de979b9c17cbc731c82ce804c4cab0
git -C ../native-megatron checkout FETCH_HEAD
make -C ../native-megatron/megatron/core/datasets
python examples/native_replay.py ../native-megatron
```

The test starts from fresh synthetic text records, raises if the reported bytes don't reproduce the native token array, and compares plain file and memory-mapped reads around two controlled packing boundaries. For the separate public-domain acceptance corpus, obtain Project Gutenberg's text 100 on your own and pass its UTF-8 file with `--corpus`; it is not needed to verify the program.

The replay supplies a tiny byte fixture tokenizer and shims for unrelated Megatron imports. The official `IndexedDatasetBuilder`, `GPTDataset` query and `__getitem__`, and C++ helper run unmodified. A simple synthetic warm-vs-cold cache test distinguishes a declared sequence extent violation from a changed token result; the latter is only established through the native reader oracle. A partial-validation test checks the reported cache sample count, not distributed training behavior.
