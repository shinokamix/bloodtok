# pulse

Fast, zero-`unsafe` Byte-Level [BPE](https://en.wikipedia.org/wiki/Byte_pair_encoding) tokenizer written in [Blood](https://github.com/anomalyco/blood).

Compatible with OpenAI `tiktoken` (`cl100k_base`, `o200k_base`, `r50k_base`, `p50k_base`, `p50k_edit`) and Hugging Face Byte-Level BPE `tokenizer.json` (`gpt2`, `qwen2.5`).

```python
import pulse_tok

enc = pulse_tok.encoding_for_model("gpt-4o")
assert enc.decode(enc.encode("hello world")) == "hello world"
```

## Performance

On `cl100k_base`, pulse reached 9.6× the throughput of `tiktoken-rs` on code and 6.8× on a 16-thread multilingual batch.

![pulse benchmarks](bench/benchmarks.svg)

Median of five runs on a Ryzen 7 7735HS (Linux x86-64) using four 5 MiB [tokbench corpora](https://huggingface.co/datasets/huggingface/tokbench-corpora) and a 20 MiB batch of 1,000 documents. Token counts and FNV-1a checksums matched across all 20 native workloads.

The v0.2.0 WebAssembly build compressed to 38 KiB and reached 136.6 MiB/s on English text with a warm cache in Node.js 26 (`cl100k_base`).

<details>
<summary>Full results and Python benchmarks</summary>

The native benchmarks use Blood with `--opt 3 --lto full` and Rust with `--release` and fat LTO. Hugging Face uses `encode_into` for single texts and the faster of its batch API and Rayon for batches. Pulse reads vocabularies from disk. `tiktoken-rs` embeds them.

### Native Pulse vs `tiktoken-rs 0.12.1`

| Encoding | Workload | tiktoken-rs | pulse | Speedup |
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

### Native Pulse vs Hugging Face `tokenizers 1.0.0`

These measurements predate explicit HF merge validation and NFC support. Re-run the benchmarks for the current implementation.

| Encoding | Workload | HF v1.0 | pulse | Speedup |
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

| Encoding | Corpus | tiktoken list | pulse list | pulse array |
|---|---|---:|---:|---:|
| `cl100k_base` | `english.txt` | 16.0 MiB/s | 64.4 MiB/s | 99.9 MiB/s |
| `cl100k_base` | `agentic-swe.txt` | 12.6 MiB/s | 67.8 MiB/s | 141.2 MiB/s |
| `o200k_base` | `english.txt` | 25.1 MiB/s | 71.7 MiB/s | 118.7 MiB/s |
| `o200k_base` | `agentic-swe.txt` | 18.0 MiB/s | 65.5 MiB/s | 128.7 MiB/s |

</details>

### Reproducing

[Build from source](#build-from-source) first.

```bash
scripts/prepare.sh
blood test
(cd bench/rust && cargo run --release --bin bench)
node tests/wasm.mjs
```

## Installation

### Python

[Prebuilt wheels](https://github.com/shinokamix/pulse/releases) include the native library.

```bash
# Linux x86-64
pip install https://github.com/shinokamix/pulse/releases/download/v0.2.0/pulse_tok-0.2.0-py3-none-manylinux_2_34_x86_64.whl

# macOS Apple Silicon
pip install https://github.com/shinokamix/pulse/releases/download/v0.2.0/pulse_tok-0.2.0-py3-none-macosx_15_0_arm64.whl
```

### CLI

```bash
curl -fsSL https://raw.githubusercontent.com/shinokamix/pulse/main/scripts/install.sh | sh
```

### Blood package

Run this in the consuming project to see the permissions Pulse requires.

```bash
blood pkg add github:shinokamix/pulse --branch=main
```

Blood lists the exported C functions. Review the list, then repeat the command with the `--allow-ffi` and `--allow-callback` flags it prints.

### Build from source

Requires [Blood](https://github.com/anomalyco/blood) `v0.0.19+` and Clang/LLVM 20+ (`lld` for WebAssembly):

```bash
blood build pulse.main --opt 3 --lto full -o pulse
blood build pulse --emit cdylib --opt 3 --lto full --emit-header pulse.h -o libpulse.so
blood build pulse --target wasm32-unknown-unknown --emit cdylib --opt z -o pulse.wasm
```

### Checking a change

Run `scripts/prepare.sh` once from the repository root. It downloads about 38 MiB of pinned vocabularies, corpora and Unicode data with curl and verifies SHA-256 checksums. Existing valid files are reused.

```bash
blood check
blood lint
blood test
```

All core tests live in `src/test.blood` and run offline with Blood alone. Run `blood test --release` to exercise optimized code. Use `blood test -k golden` for the seven real encodings or `blood test -k contract` for synthetic models. The synthetic tests work on a fresh checkout without downloads.

The suite includes selected [OpenAI tiktoken 0.14.0 cases](https://github.com/openai/tiktoken/blob/0.14.0/tests/test_encoding.py) for whitespace, special tokens, repeated input and incomplete UTF-8. Run `blood test -k Unicode` to check all [NFC normalization vectors](https://www.unicode.org/Public/16.0.0/ucd/NormalizationTest.txt) and [general categories](https://www.unicode.org/Public/18.0.0/ucd/extracted/DerivedGeneralCategory.txt). The versions match the two tables in Pulse. NFC uses Unicode 16.0 and pre-tokenization uses Unicode 18.0.

The tests compare exact token IDs and decoded text in `tests/` with cached, uncached and parallel results. For large inputs they compare SHA-256 digests of the token streams. Vocabulary checks include reserved gaps, raw bytes and re-encoding valid UTF-8. A native test failure never rewrites a fixture.

### Integration and reference checks

After building the shared library, run `PYTHONPATH=python python3 python/test.py` for the Python bindings and `node tests/wasm.mjs` after building WebAssembly. CI checks CLI, Python and WebAssembly and runs both debug and optimized native tests on pull requests and pushes to main.

The independent reference check runs in Rust against `tiktoken-rs` and Hugging Face `tokenizers` without loading Pulse. It runs weekly, on manual runs and before releases.

```bash
(cd bench/rust && cargo run --release --bin reference)
```

For intentional changes to the reference inputs or versions, run `(cd bench/rust && cargo run --release --bin reference -- --update)`, review the fixture diff and rerun `blood test`. Keep the expected results fixed while optimizing the core.

### Vocabulary and decode errors

Both loaders require all 256 single bytes, unique mergeable byte sequences and unique IDs. GPT-2 can list the same special token in both `model.vocab` and `added_tokens` when the text and ID agree.

The HF loader supports the GPT-2 ByteLevel and Qwen2.5 Split + ByteLevel profiles with explicit BPE pairs. It verifies short vocabulary entries against the merge list at load time before enabling direct lookup. Ordinary added tokens match in both modes. Special tokens match in `.WithSpecial`. Qwen2.5 applies NFC to ordinary text, so decoding can return canonically composed text. The NFC tables in `src/nfc_data.blood` follow Unicode 16.0.0 and are verified against `NormalizationTest.txt`.

The loader rejects unsupported configurations including prefix spaces, dropout, other normalizers, normalized added tokens with NFC, and added tokens with word or whitespace constraints.

Blood reports `LoadError` for an invalid vocabulary and `UnknownToken` for an unknown ID. Python raises `KeyError` for an unknown ID. The CLI exits with status 2 and writes no partial text.

## Usage

### Blood

`load_vocab_file(path, name)` reads Hugging Face vocabularies from `.json` files and tiktoken ranks from other files. Use `tok.encode(text)` for a single request. By default, `encode`, `count` and `encode_batch` treat special tokens as ordinary text. Pass `.WithSpecial` to recognize them.

For repeated requests, create one encoder per worker. Each encoder borrows the vocabulary and owns its work buffers. `encode_into` appends IDs to the output, so clear the buffer between requests.

```blood
let encoder = tok.encoder()
let ids = Vec.with_capacity<u32>(4096u64)
encoder.encode_into("hello", mut ids)
ids.clear()
encoder.encode_into("<|endoftext|>", mut ids, .WithSpecial)
```

`tok.encoder(false)` disables caching. `encoder.clear_cache()` discards cached results.

### C and WebAssembly

`pulse_load` takes the vocabulary bytes, the UTF-8 encoding name and a format code. Use `0` for tiktoken and `1` for Hugging Face JSON. A zero handle indicates a load error. For `pulse_encode`, mode `0` treats special tokens as ordinary text and mode `1` recognizes them.

Check the status before reading the length. For an unknown ID, `pulse_decode` returns `-4`, leaves the destination untouched and puts the first unknown ID in `out_len[0]`.

### Python

```python
import pulse_tok

# OpenAI encodings (.tiktoken, SHA-256 verified & cached)
enc = pulse_tok.get_encoding("o200k_base")
ids = enc.encode("Hello, world!")                 # raises ValueError on disallowed special tokens
ids = enc.encode("a<|endoftext|>b", allowed_special="all")
text = enc.decode(ids)

# Copy-safe array('I') without Python int-list boxing
arr = enc.encode_ordinary_array(b"Hello, world!")
count = enc.count_ordinary("Hello, world!")

# Hugging Face tokenizer.json (gpt2, qwen2.5)
qwen = pulse_tok.from_hf_json("qwen25_tokenizer.json", "qwen2.5")
ids = qwen.encode_ordinary("Привет, мир!")
```

### CLI

```bash
# Count tokens from stdin or file
echo "Hello, world!" | pulse count o200k_base o200k_base.tiktoken
pulse count cl100k_base cl100k_base.tiktoken document.txt

# Encode (with optional --special) and decode
echo "Hello, world!" | pulse encode o200k_base o200k_base.tiktoken
pulse decode o200k_base o200k_base.tiktoken "[13225,11,2375,0]"

# Built-in benchmark (cold/warm 1T & multi-thread batch)
pulse bench cl100k_base cl100k_base.tiktoken english.txt 5 --cold
pulse bench-batch cl100k_base cl100k_base.tiktoken batch_1000.jsonl 5
```

## License

MIT
