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

In Python, `bloodtok` reaches **3.2–4.9×** `tiktoken`'s throughput returning `list[int]` and **7.8–12.3×** returning `array('I')`, and matches or beats Hugging Face `tokenizers 1.0.1` on `gpt2` (`1.0–1.7×` via `array`). In native Blood, it reaches **11.1×** `tiktoken-rs` single-threaded, **6.7×** on a 16-thread multilingual batch, and **5.0–6.7×** faster vocabulary loads.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="bench/benchmarks-dark.svg">
  <img alt="bloodtok benchmarks" src="bench/benchmarks-light.svg">
</picture>

Median of 5 runs on a Ryzen 7 7735HS (Linux x86-64, 16 threads) over four 5 MiB [tokbench corpora](https://huggingface.co/datasets/huggingface/tokbench-corpora) and a 20 MiB 1,000-document batch with cold cache per run. Token counts and FNV-1a checksums matched across all 20 native and 20 Python workloads.

<details>
<summary>Full results and reproduction</summary>

Native builds use Blood `--opt 3 --lto full` and Rust `--release` with fat LTO. Hugging Face uses `encode_into` for single texts and the faster of its batch API and Rayon for batches. `bloodtok` reads vocabularies from disk; `tiktoken-rs` embeds them.

### Python bindings vs `tiktoken 0.14.0` (Python 3.13.18)

| Encoding | Workload | tiktoken | bloodtok `list` | bloodtok `array` | bloodtok `count` |
|---|---|---:|---:|---:|---:|
| `o200k_base` | `english.txt` | 24.5 MiB/s | 56.0 MiB/s (2.3×) | 118.4 MiB/s (4.8×) | 151.6 MiB/s (6.2×) |
| `o200k_base` | `agentic-swe.txt` | 18.1 MiB/s | 58.8 MiB/s (3.2×) | 142.0 MiB/s (7.8×) | 147.9 MiB/s (8.2×) |
| `o200k_base` | `russian.txt` | 20.9 MiB/s | 33.4 MiB/s (1.6×) | 40.5 MiB/s (1.9×) | 41.1 MiB/s (2.0×) |
| `o200k_base` | `chinese.txt` | 14.5 MiB/s | 19.0 MiB/s (1.3×) | 23.9 MiB/s (1.7×) | 24.4 MiB/s (1.7×) |
| `o200k_base` | 16T batch | 94.4 MiB/s | 74.5 MiB/s (0.79×) | — | — |
| `cl100k_base` | `english.txt` | 17.7 MiB/s | 70.8 MiB/s (4.0×) | 166.6 MiB/s (9.4×) | 171.3 MiB/s (9.7×) |
| `cl100k_base` | `agentic-swe.txt` | 12.3 MiB/s | 60.4 MiB/s (4.9×) | 152.2 MiB/s (12.3×) | 151.7 MiB/s (12.3×) |
| `cl100k_base` | `russian.txt` | 15.2 MiB/s | 29.1 MiB/s (1.9×) | 40.8 MiB/s (2.7×) | 40.7 MiB/s (2.7×) |
| `cl100k_base` | `chinese.txt` | 14.5 MiB/s | 22.5 MiB/s (1.6×) | 34.9 MiB/s (2.4×) | 35.2 MiB/s (2.4×) |
| `cl100k_base` | 16T batch | 71.4 MiB/s | 62.7 MiB/s (0.88×) | — | — |

### Python bindings vs Hugging Face `tokenizers 1.0.1` (Python 3.13.18)

| Encoding | Workload | tokenizers | bloodtok `list` | bloodtok `array` | bloodtok `count` |
|---|---|---:|---:|---:|---:|
| `gpt2` | `english.txt` | 111.6 MiB/s | 57.6 MiB/s (0.52×) | 115.1 MiB/s (1.03×) | 119.2 MiB/s (1.07×) |
| `gpt2` | `agentic-swe.txt` | 86.6 MiB/s | 49.0 MiB/s (0.57×) | 142.7 MiB/s (1.7×) | 145.2 MiB/s (1.7×) |
| `gpt2` | `russian.txt` | 41.5 MiB/s | 22.3 MiB/s (0.54×) | 42.0 MiB/s (1.01×) | 42.4 MiB/s (1.02×) |
| `gpt2` | `chinese.txt` | 38.8 MiB/s | 22.3 MiB/s (0.58×) | 39.7 MiB/s (1.02×) | 39.5 MiB/s (1.02×) |
| `gpt2` | 16T batch | 90.9 MiB/s | 43.2 MiB/s (0.48×) | — | — |
| `qwen2.5` | `english.txt` | 106.4 MiB/s | 52.2 MiB/s (0.49×) | 92.4 MiB/s (0.87×) | 92.9 MiB/s (0.87×) |
| `qwen2.5` | `agentic-swe.txt` | 97.3 MiB/s | 23.5 MiB/s (0.24×) | 30.8 MiB/s (0.32×) | 30.9 MiB/s (0.32×) |
| `qwen2.5` | `russian.txt` | 51.2 MiB/s | 13.7 MiB/s (0.27×) | 15.2 MiB/s (0.30×) | 15.1 MiB/s (0.29×) |
| `qwen2.5` | `chinese.txt` | 28.4 MiB/s | 14.7 MiB/s (0.52×) | 17.3 MiB/s (0.61×) | 17.5 MiB/s (0.61×) |
| `qwen2.5` | 16T batch | 134.3 MiB/s | 72.9 MiB/s (0.54×) | — | — |

### Native bloodtok vs `tiktoken-rs 0.12.1`

| Encoding | Workload | tiktoken-rs | bloodtok | Speedup |
|---|---|---:|---:|---:|
| `o200k_base` | Load | 92.8 ms | 13.9 ms | 6.7× |
| `o200k_base` | `english.txt` | 34.7 MiB/s | 160.3 MiB/s | 4.6× |
| `o200k_base` | `agentic-swe.txt` | 23.4 MiB/s | 147.7 MiB/s | 6.3× |
| `o200k_base` | `russian.txt` | 23.5 MiB/s | 42.1 MiB/s | 1.8× |
| `o200k_base` | `chinese.txt` | 16.9 MiB/s | 25.8 MiB/s | 1.5× |
| `o200k_base` | 16T batch | 113.0 MiB/s | 465.1 MiB/s | 4.1× |
| `cl100k_base` | Load | 40.4 ms | 8.0 ms | 5.0× |
| `cl100k_base` | `english.txt` | 22.7 MiB/s | 175.8 MiB/s | 7.8× |
| `cl100k_base` | `agentic-swe.txt` | 15.0 MiB/s | 166.8 MiB/s | 11.1× |
| `cl100k_base` | `russian.txt` | 17.5 MiB/s | 41.1 MiB/s | 2.4× |
| `cl100k_base` | `chinese.txt` | 17.7 MiB/s | 36.0 MiB/s | 2.0× |
| `cl100k_base` | 16T batch | 84.0 MiB/s | 558.4 MiB/s | 6.7× |

### Native bloodtok vs Hugging Face `tokenizers 1.0.0`

| Encoding | Workload | tokenizers | bloodtok | Speedup |
|---|---|---:|---:|---:|
| `gpt2` | Load | 83.4 ms | 33.1 ms | 2.5× |
| `gpt2` | `english.txt` | 303.1 MiB/s | 122.0 MiB/s | 0.40× |
| `gpt2` | `agentic-swe.txt` | 245.9 MiB/s | 154.4 MiB/s | 0.63× |
| `gpt2` | `russian.txt` | 96.5 MiB/s | 42.8 MiB/s | 0.44× |
| `gpt2` | `chinese.txt` | 63.0 MiB/s | 39.5 MiB/s | 0.63× |
| `gpt2` | 16T batch | 959.5 MiB/s | 548.3 MiB/s | 0.57× |
| `qwen2.5` | Load | 316.0 ms | 106.2 ms | 3.0× |
| `qwen2.5` | `english.txt` | 232.1 MiB/s | 96.3 MiB/s | 0.41× |
| `qwen2.5` | `agentic-swe.txt` | 235.0 MiB/s | 30.4 MiB/s | 0.13× |
| `qwen2.5` | `russian.txt` | 39.3 MiB/s | 14.7 MiB/s | 0.37× |
| `qwen2.5` | `chinese.txt` | 32.4 MiB/s | 16.6 MiB/s | 0.51× |
| `qwen2.5` | 16T batch | 531.8 MiB/s | 268.6 MiB/s | 0.51× |

### Reproducing

```bash
scripts/prepare.sh
bench/run.sh
```

`bench/run.sh` builds release binaries, runs Rust, Blood, and Python suites, asserts 100% token/FNV-1a parity, regenerates `bench/benchmarks-{dark,light}.svg`, and prints these tables.

</details>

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

`Encoding` is thread-safe: all threads share one immutable Blood vocabulary while keeping lock-free per-thread encoders.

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

## Verification

```bash
scripts/prepare.sh          # downloads ~38 MiB of pinned vocabs, corpora, and Unicode data (SHA-256 verified)
blood check && blood lint
blood test --release        # golden fixtures, contract tests, Unicode 16 NFC & Unicode 18 GeneralCategory
```

Independent Rust parity check against `tiktoken-rs` and Hugging Face `tokenizers`:

```bash
(cd bench/rust && cargo run --release --bin reference)
```

Build the Python native library from source (requires [Blood](https://github.com/anomalyco/blood) `v0.0.19+` and Clang/LLVM 20+):

```bash
blood build bloodtok_ffi --emit cdylib --opt 3 --lto full -o libbloodtok.so
PYTHONPATH=python python3 python/test.py
```

## License

MIT
