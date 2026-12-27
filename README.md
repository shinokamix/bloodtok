# bloodtok

Fast, zero-`unsafe` Byte-Level BPE tokenizer written in [Blood](https://github.com/anomalyco/blood), with drop-in Python bindings.

Drop-in replacement for OpenAI `tiktoken` (`o200k_base`, `cl100k_base`, `r50k_base`, `p50k_base`, `p50k_edit`) with support for Hugging Face Byte-Level BPE `tokenizer.json` (`gpt2`, `qwen2.5`). Bit-identical outputs verified against `tiktoken` and Hugging Face `tokenizers` via 64-bit FNV-1a checksums and Unicode 16/18 conformance suites.

## Install

Prebuilt wheels ship the native library for Linux x86-64, Linux ARM64, and macOS Apple Silicon (macOS 13+) — no Blood compiler required:

```bash
pip install bloodtok
```

```python
import bloodtok

enc = bloodtok.encoding_for_model("gpt-4o")
ids = enc.encode("hello world")
assert enc.decode(ids) == "hello world"
```

For Blood projects:

```bash
blood pkg add github:shinokamix/bloodtok --branch=main
```

## Benchmarks

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="bench/benchmarks-dark.svg">
  <img alt="bloodtok benchmark results" src="bench/benchmarks-light.svg">
</picture>

Measured on a Ryzen 7 7735HS (Linux x86-64, 16 threads). Each single-document result is the median of five runs on a 5 MiB corpus. The parallel workload contains 1,000 documents totalling 20 MiB. The harness clears bloodtok's word cache before each single-document measurement.

Run `scripts/prepare.sh` and `bench/run.sh` to reproduce the measurements. The harness checks token counts and FNV-1a digests for native encoders, compares Python ID sequences, regenerates both charts and prints the full tables.

## Usage

### Python

```python
import bloodtok

# OpenAI encodings (.tiktoken, SHA-256 verified and cached)
enc = bloodtok.get_encoding("o200k_base")
ids = enc.encode("Hello, world!")                 # raises ValueError on disallowed special tokens
ids = enc.encode("a<|endoftext|>b", allowed_special="all")
text = enc.decode(ids)

# Zero int-list boxing: copy-safe array('I') (directly consumable by NumPy / PyTorch)
arr = enc.encode_ordinary_array(b"Hello, world!")
count = enc.count_ordinary("Hello, world!")

# Hugging Face tokenizer.json (profile auto-detected)
qwen = bloodtok.from_hf_json("qwen25_tokenizer.json")
ids = qwen.encode_ordinary("Привет, мир!")
```

`Encoding` is thread-safe: all threads share one immutable Blood vocabulary while borrowing pooled reusable Blood encoders.

### Blood

```blood
let tok = bloodtok.load_tiktoken_file("cl100k_base.tiktoken", "cl100k_base")?
let encoder = tok.encoder()
let ids = Vec.with_capacity<u32>(4096u64)

encoder.encode_into("hello", mut ids)
ids.clear()
encoder.encode_into("<|endoftext|>", mut ids, .WithSpecial)
```

Use `load_hf_json_file(path)` for Hugging Face `tokenizer.json` files and `tok.encode_batch(docs)` for parallel multi-document encoding. Pass `tok.encoder(false)` to disable caching or call `encoder.clear_cache()`.

Use `tok.count(bytes)` to count tokens without retaining the entire result. Long pieces and Unicode normalization can still require temporary storage. When managing worker buffers explicitly, pass a worker-local `Scratch.new()` to `tok.encode_with(bytes, mut scratch, mut ids)` or `tok.count_with(bytes, mut scratch)`. Switching vocabularies automatically clears cached token IDs.

## How encoding works

[The pipeline](src/pipeline.blood) matches raw added tokens, applies NFC to the remaining text when configured, then matches normalized tokens. The pre-tokenizer splits each remaining segment into pieces. Encoding and counting share this path.

[One BPE loop](src/bpe.blood) starts with byte symbols. A priority queue selects the lowest rank, breaking ties by the leftmost byte offset. Each merge changes at most two neighbouring pairs. The model determines how to look up a rule.

- OpenAI uses the rank of the concatenated bytes as both priority and output ID. A whole-piece vocabulary hit can be emitted immediately.
- Hugging Face uses explicit pairs of token IDs. The last occurrence of a repeated pair sets its priority. A whole-piece hit bypasses merging only with `ignore_merges`.

[Added tokens](src/added_vocabulary.blood) use a prefix tree for each matching stage. The first matching position wins, then the longest permitted spelling, then the lowest ID. `single_word` checks both neighbours before `lstrip` and `rstrip` consume whitespace. When an added token shares a model ID, merging and decoding retain the model's original bytes.

The library supports deterministic ByteLevel models with a complete byte alphabet. A tokenizer owns the vocabulary and rules. Each worker owns [reusable storage](src/scratch.blood) for the current piece and an optional cache. The cache starts at 256 slots and grows with the input up to 32,768 slots. Cache hits compare the original bytes.

## Verification

```bash
scripts/prepare.sh          # downloads ~38 MiB of pinned vocabs, corpora, and Unicode data (SHA-256 verified)
blood check && blood lint --dead
blood test --release        # golden fixtures, contract tests, Unicode 16 NFC & Unicode 18 GeneralCategory
```

Independent Rust parity check against `tiktoken-rs` and Hugging Face `tokenizers`:

```bash
(cd bench/rust && cargo run --release --bin reference)
```

Build the Python native library from source (requires [Blood](https://github.com/anomalyco/blood) `v0.0.24+` and Clang/LLVM 20+):

```bash
blood build bloodtok_ffi --emit cdylib --opt 3 --lto full -o libbloodtok.so
```

## License

Bloodtok is licensed under MIT. The Unicode data tables are covered by the Unicode License v3. Both notices are in [LICENSE](LICENSE).
