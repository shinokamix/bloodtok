# bloodtok

Fast, zero-`unsafe` Byte-Level [BPE](https://en.wikipedia.org/wiki/Byte_pair_encoding) tokenizer written in [Blood](https://github.com/anomalyco/blood), with drop-in Python bindings.

Compatible with OpenAI `tiktoken` (`cl100k_base`, `o200k_base`, `r50k_base`, `p50k_base`, `p50k_edit`) and Hugging Face Byte-Level BPE `tokenizer.json` (`gpt2`, `qwen2.5`).

```python
import bloodtok

enc = bloodtok.encoding_for_model("gpt-4o")
assert enc.decode(enc.encode("hello world")) == "hello world"
```

## Performance

On `cl100k_base`, bloodtok reached 9.6× the throughput of `tiktoken-rs` on code and 6.8× on a 16-thread multilingual batch.

![bloodtok benchmarks](bench/benchmarks.svg)

Median of five runs on a Ryzen 7 7735HS (Linux x86-64) using four 5 MiB [tokbench corpora](https://huggingface.co/datasets/huggingface/tokbench-corpora) and a 20 MiB batch of 1,000 documents. Token counts and FNV-1a checksums matched across all 20 native workloads.

<details>
<summary>Full results and Python benchmarks</summary>

The native benchmarks use Blood with `--opt 3 --lto full` and Rust with `--release` and fat LTO. Hugging Face uses `encode_into` for single texts and the faster of its batch API and Rayon for batches. bloodtok reads vocabularies from disk. `tiktoken-rs` embeds them.

### Native bloodtok vs `tiktoken-rs 0.12.1`

| Encoding | Workload | tiktoken-rs | bloodtok | Speedup |
|---|---|---:|---:|---:|
| `cl100k_base` | Load | 43.0 ms | 9.1 ms | 4.7× |
| `cl100k_base` | `english.txt` | 21.8 MiB/s | 186.2 MiB/s | 8.5× |
| `cl100k_base` | `agentic-swe.txt` | 15.2 MiB/s | 145.7 MiB/s | 9.6× |
| `cl100k_base` | `russian.txt` | 17.8 MiB/s | 39.8 MiB/s | 2.2× |
| `cl100k_base` | `chinese.txt` | 17.4 MiB/s | 35.0 MiB/s | 2.0× |
| `cl100k_base` | 16T batch | 83.3 MiB/s | 564.1 MiB/s | 6.8× |
| `o200k_base` | Load | 97.6 ms | 20.7 ms | 4.7× |
| `o200k_base` | `english.txt` | 33.2 MiB/s | 174.3 MiB/s | 5.3× |
| `o200k_base` | `agentic-swe.txt` | 23.5 MiB/s | 137.5 MiB/s | 5.8× |
| `o200k_base` | `russian.txt` | 23.6 MiB/s | 42.1 MiB/s | 1.8× |
| `o200k_base` | `chinese.txt` | 14.1 MiB/s | 21.0 MiB/s | 1.5× |
| `o200k_base` | 16T batch | 109.1 MiB/s | 463.9 MiB/s | 4.3× |

### Native bloodtok vs Hugging Face `tokenizers 1.0.0`

These measurements predate explicit HF merge validation and NFC support. Re-run the benchmarks for the current implementation.

| Encoding | Workload | HF v1.0 | bloodtok | Speedup |
|---|---|---:|---:|---:|
| `gpt2` | Load | 102.8 ms | 6.7 ms | 15.3× |
| `gpt2` | `english.txt` | 273.1 MiB/s | 217.3 MiB/s | 0.80× |
| `gpt2` | `agentic-swe.txt` | 228.8 MiB/s | 211.3 MiB/s | 0.92× |
| `gpt2` | `russian.txt` | 89.2 MiB/s | 57.0 MiB/s | 0.64× |
| `gpt2` | `chinese.txt` | 54.5 MiB/s | 57.9 MiB/s | 1.06× |
| `gpt2` | 16T batch | 862.1 MiB/s | 802.3 MiB/s | 0.93× |
| `qwen2.5` | Load | 385.5 ms | 24.5 ms | 15.7× |
| `qwen2.5` | `english.txt` | 221.6 MiB/s | 179.5 MiB/s | 0.81× |
| `qwen2.5` | `agentic-swe.txt` | 212.9 MiB/s | 142.1 MiB/s | 0.67× |
| `qwen2.5` | `russian.txt` | 36.1 MiB/s | 35.8 MiB/s | 0.99× |
| `qwen2.5` | `chinese.txt` | 26.6 MiB/s | 20.6 MiB/s | 0.78× |
| `qwen2.5` | 16T batch | 594.1 MiB/s | 460.1 MiB/s | 0.77× |

### Python bindings vs `tiktoken 0.14.0`

| Encoding | Corpus | tiktoken list | bloodtok list | bloodtok array |
|---|---|---:|---:|---:|
| `cl100k_base` | `english.txt` | 16.0 MiB/s | 64.4 MiB/s | 99.9 MiB/s |
| `cl100k_base` | `agentic-swe.txt` | 12.6 MiB/s | 67.8 MiB/s | 141.2 MiB/s |
| `o200k_base` | `english.txt` | 25.1 MiB/s | 71.7 MiB/s | 118.7 MiB/s |
| `o200k_base` | `agentic-swe.txt` | 18.0 MiB/s | 65.5 MiB/s | 128.7 MiB/s |

</details>

### Reproducing

```bash
scripts/prepare.sh
blood test --release
(cd bench/rust && cargo run --release --bin bench)
blood run --release bloodtok_bench.main -- single -e cl100k_base data/vocabs/cl100k_base.tiktoken data/corpora/english.txt 5 --cold
blood run --release bloodtok_bench.main -- batch -e cl100k_base data/vocabs/cl100k_base.tiktoken data/corpora/batch_1000.jsonl 5
```

## Installation

### Python

Prebuilt wheels include the native library for Linux x86-64, Linux ARM64, and macOS Apple Silicon (macOS 13+):

```bash
pip install bloodtok
```

Wheels are also attached to [GitHub Releases](https://github.com/shinokamix/bloodtok/releases).

### Blood package

```bash
blood pkg add github:shinokamix/bloodtok --branch=main
```

### Build from source

Requires [Blood](https://github.com/anomalyco/blood) `v0.0.19+` and Clang/LLVM 20+:

```bash
blood build bloodtok_ffi --emit cdylib --opt 3 --lto full -o libbloodtok.so
PYTHONPATH=python python3 python/test.py
```

## Usage

### Python

```python
import bloodtok

# OpenAI encodings (.tiktoken, SHA-256 verified & cached)
enc = bloodtok.get_encoding("o200k_base")
ids = enc.encode("Hello, world!")                 # raises ValueError on disallowed special tokens
ids = enc.encode("a<|endoftext|>b", allowed_special="all")
text = enc.decode(ids)

# Copy-safe array('I') without Python int-list boxing
arr = enc.encode_ordinary_array(b"Hello, world!")
count = enc.count_ordinary("Hello, world!")

# Hugging Face tokenizer.json (profile auto-detected)
qwen = bloodtok.from_hf_json("qwen25_tokenizer.json")
ids = qwen.encode_ordinary("Привет, мир!")
```

### Blood

`load_tiktoken_file(path, encoding_name)` loads OpenAI `.tiktoken` rank files (`cl100k_base`, `o200k_base`, `r50k_base`, `p50k_base`, `p50k_edit`). `load_hf_json_file(path)` loads Hugging Face Byte-Level BPE `tokenizer.json` files and auto-detects the pre-tokenization profile. Use `tok.encode(text)` for a single request. By default, `encode`, `count` and `encode_batch` treat special tokens as ordinary text. Pass `.WithSpecial` to recognize them.

For repeated requests, create one encoder per worker. Each encoder borrows the vocabulary and owns its work buffers. `encode_into` appends IDs to the output, so clear the buffer between requests.

```blood
let encoder = tok.encoder()
let ids = Vec.with_capacity<u32>(4096u64)
encoder.encode_into("hello", mut ids)
ids.clear()
encoder.encode_into("<|endoftext|>", mut ids, .WithSpecial)
```

`tok.encoder(false)` disables caching. `encoder.clear_cache()` discards cached results.

## Verification

Run `scripts/prepare.sh` once from the repository root. It downloads about 38 MiB of pinned vocabularies, corpora and Unicode data with curl and verifies SHA-256 checksums. Existing valid files are reused.

```bash
blood check
blood lint
blood test
blood test --release
```

All core tests live in `src/test.blood` and run offline with Blood alone. Use `blood test -k golden` for the seven real encodings or `blood test -k contract` for synthetic models. The synthetic tests work on a fresh checkout without downloads.

The suite includes selected [OpenAI tiktoken 0.14.0 cases](https://github.com/openai/tiktoken/blob/0.14.0/tests/test_encoding.py) for whitespace, special tokens, repeated input and incomplete UTF-8. Run `blood test -k Unicode` to check all [NFC normalization vectors](https://www.unicode.org/Public/16.0.0/ucd/NormalizationTest.txt) and [general categories](https://www.unicode.org/Public/18.0.0/ucd/extracted/DerivedGeneralCategory.txt). NFC uses Unicode 16.0 and pre-tokenization uses Unicode 18.0.

The independent reference check runs in Rust against `tiktoken-rs` and Hugging Face `tokenizers` without loading bloodtok. It runs weekly, on manual runs and before releases.

```bash
(cd bench/rust && cargo run --release --bin reference)
```

For intentional changes to the reference inputs or versions, run `(cd bench/rust && cargo run --release --bin reference -- --update)`, review the fixture diff and rerun `blood test`. Keep the expected results fixed while optimizing the core.

### Vocabulary and decode errors

Both loaders require all 256 single bytes, unique mergeable byte sequences and unique IDs. GPT-2 can list the same special token in both `model.vocab` and `added_tokens` when the text and ID agree.

The HF loader supports the GPT-2 ByteLevel and Qwen2.5 Split + ByteLevel profiles with explicit BPE pairs. It verifies short vocabulary entries against the merge list at load time before enabling direct lookup. Ordinary added tokens match in both modes. Special tokens match in `.WithSpecial`. Qwen2.5 applies NFC to ordinary text, so decoding can return canonically composed text.

The loader rejects unsupported configurations including prefix spaces, dropout, other normalizers, normalized added tokens with NFC, and added tokens with word or whitespace constraints.

Blood reports `LoadError` for an invalid vocabulary and `UnknownToken` for an unknown ID. Python raises `ValueError` for an invalid vocabulary and `KeyError` for an unknown ID.

## License

MIT
