#!/usr/bin/env bash
# Fetch immutable inputs once. Existing validated files need no network.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/vocabs data/corpora data/unicode
if command -v sha256sum >/dev/null; then
  checksum=(sha256sum)
else
  checksum=(shasum -a 256)
fi
tmp=
trap 'if [[ -n "$tmp" ]]; then rm -f "$tmp"; fi' EXIT
fetch() {
  local file=$1 digest=$2 url=$3
  if [[ -f "$file" ]] && [[ "$("${checksum[@]}" < "$file")" == "$digest "* ]]; then
    return
  fi
  tmp=$(mktemp "$file.XXXXXX")
  curl --fail --location --silent --show-error --retry 3 "$url" -o "$tmp"
  if [[ "$("${checksum[@]}" < "$tmp")" != "$digest "* ]]; then
    echo "Unexpected SHA-256 for $file" >&2
    exit 1
  fi
  chmod 644 "$tmp"
  mv "$tmp" "$file"
  tmp=
}
openai=https://openaipublic.blob.core.windows.net/encodings
hf=https://huggingface.co
corpora=$hf/datasets/huggingface/tokbench-corpora/resolve/bafa2fb4795b3bff1ae0c883c9abcb016fdc5964/fixtures
fetch data/vocabs/cl100k_base.tiktoken 223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7 "$openai/cl100k_base.tiktoken"
fetch data/vocabs/gpt2_tokenizer.json 8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6 "$hf/openai-community/gpt2/resolve/607a30d783dfa663caf39e06633721c8d4cfcd7e/tokenizer.json"
fetch data/vocabs/o200k_base.tiktoken 446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d "$openai/o200k_base.tiktoken"
fetch data/vocabs/p50k_base.tiktoken 94b5ca7dff4d00767bc256fdd1b27e5b17361d7b8a5f968547f9f23eb70d2069 "$openai/p50k_base.tiktoken"
fetch data/vocabs/qwen25_tokenizer.json c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539 "$hf/Qwen/Qwen2.5-7B-Instruct/resolve/a09a35458c702b33eeacc393d103063234e8bc28/tokenizer.json"
fetch data/vocabs/r50k_base.tiktoken 306cd27f03c1a714eca7108e03d66b7dc042abe8c258b44c199a7ed9838dd930 "$openai/r50k_base.tiktoken"
fetch data/corpora/agentic-swe.txt a87d64294615569a06a0badc1440b57c55f3d69fa823cf8274ee95c1ba3ff11a "$corpora/agentic-swe.txt"
fetch data/corpora/chinese.txt bb23e89d06cd374d3c2d912a6bcd251ee0ab3aaf25817cc67b8c90691b152318 "$corpora/chinese.txt"
fetch data/corpora/english.txt dc2e95bb6adaaa6a8b1008b0175bdcd40435ff8af871f22412aaa6d68378d196 "$corpora/english.txt"
fetch data/corpora/russian.txt 62241242c43adf2fea1cb3fe7a69306476f117d8fb8db495c2d0eef056e09f40 "$corpora/russian.txt"
fetch data/unicode/NormalizationTest.txt d811971453e7075e1ad56fb1b301eece5aa80757b81f6156e74a1bfb3ae5ceb1 https://www.unicode.org/Public/16.0.0/ucd/NormalizationTest.txt
fetch data/unicode/DerivedGeneralCategory.txt d6b151d2d40ee9b1876d26f417980f45ffae47b6055ccf7203cb31f07a030f94 https://www.unicode.org/Public/18.0.0/ucd/extracted/DerivedGeneralCategory.txt
