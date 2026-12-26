#!/usr/bin/env python3
"""Python binding benchmark comparing bloodtok against OpenAI tiktoken and HF tokenizers.

Outputs structured lines consumed by `bloodtok_bench chart`:
  META tiktoken_version <ver>
  META tokenizers_version <ver>
  META python_version <ver>
  PY_1T <engine> <enc> <corpus> <rival_mib_s> <bt_list_mib_s> <bt_array_mib_s> <bt_count_mib_s> <tokens>
  PY_MT <engine> <enc> batch_1000 <threads> <rival_mib_s> <bt_list_mib_s> <tokens>
"""

from __future__ import annotations

import json
import os
import platform
import statistics
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY_PKG_DIR = os.path.join(REPO_ROOT, "python")
if PY_PKG_DIR not in sys.path:
    sys.path.insert(0, PY_PKG_DIR)

import bloodtok  # noqa: E402
import tiktoken  # noqa: E402
import tokenizers  # noqa: E402

CORPORA = ("english.txt", "agentic-swe.txt", "russian.txt", "chinese.txt")
TIKTOKEN_ENCODINGS = ("o200k_base", "cl100k_base")
HF_ENCODINGS = (
    ("gpt2", "gpt2_tokenizer.json"),
    ("qwen2.5", "qwen25_tokenizer.json"),
)


def median_s(iters: int, fn, setup=None):
    if setup:
        setup()
    last = fn()  # warmup
    times = []
    for _ in range(iters):
        if setup:
            setup()
        t0 = time.perf_counter()
        last = fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times), last


def bench_pair(
    engine: str,
    enc_name: str,
    bt: bloodtok.Encoding,
    rival_1t,
    rival_mt,
    texts: dict[str, str],
    raw_bytes: dict[str, bytes],
    batch_docs: list[str],
    batch_mib: float,
    iters: int,
    threads: int,
) -> None:
    for cname in CORPORA:
        text = texts[cname]
        raw = raw_bytes[cname]
        mib = len(raw) / (1024.0 * 1024.0)

        t_rival, ids_rival = median_s(iters, lambda: rival_1t(text))
        t_list, ids_bt = median_s(iters, lambda: bt.encode_ordinary(text), setup=bt.clear_cache)
        t_arr, arr_bt = median_s(iters, lambda: bt.encode_ordinary_array(raw), setup=bt.clear_cache)
        t_cnt, cnt_bt = median_s(iters, lambda: bt.count_ordinary(text), setup=bt.clear_cache)

        if ids_bt != ids_rival:
            raise RuntimeError(f"Parity mismatch (list) on {engine}/{enc_name}/{cname}")
        if list(arr_bt) != ids_rival:
            raise RuntimeError(f"Parity mismatch (array) on {engine}/{enc_name}/{cname}")
        if cnt_bt != len(ids_rival):
            raise RuntimeError(f"Parity mismatch (count) on {engine}/{enc_name}/{cname}")

        print(
            f"PY_1T {engine} {enc_name} {cname} "
            f"{mib / t_rival:.2f} {mib / t_list:.2f} {mib / t_arr:.2f} {mib / t_cnt:.2f} {len(ids_rival)}"
        )

    t_rival_mt, batch_rival = median_s(iters, lambda: rival_mt(batch_docs))
    t_bt_mt, batch_bt = median_s(
        iters, lambda: bt.encode_ordinary_batch(batch_docs, num_threads=threads)
    )
    if batch_bt != batch_rival:
        raise RuntimeError(f"Parity mismatch (batch) on {engine}/{enc_name}")
    total_toks = sum(len(row) for row in batch_rival)
    print(
        f"PY_MT {engine} {enc_name} batch_1000 {threads} "
        f"{batch_mib / t_rival_mt:.2f} {batch_mib / t_bt_mt:.2f} {total_toks}"
    )


def main() -> int:
    iters = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    threads = os.cpu_count() or 8
    corpora_dir = os.path.join(REPO_ROOT, "data", "corpora")
    vocab_dir = os.path.join(REPO_ROOT, "data", "vocabs")

    texts = {}
    raw_bytes = {}
    for name in CORPORA:
        with open(os.path.join(corpora_dir, name), "rb") as f:
            b = f.read()
        raw_bytes[name] = b
        texts[name] = b.decode("utf-8")

    with open(os.path.join(corpora_dir, "batch_1000.jsonl"), "r", encoding="utf-8") as f:
        batch_docs = [json.loads(line) for line in f if line.strip()]
    batch_mib = sum(len(d.encode("utf-8")) for d in batch_docs) / (1024.0 * 1024.0)

    print(f"META tiktoken_version {tiktoken.__version__}")
    print(f"META tokenizers_version {tokenizers.__version__}")
    print(f"META python_version {platform.python_version()}")

    for enc_name in TIKTOKEN_ENCODINGS:
        tt = tiktoken.get_encoding(enc_name)
        bt = bloodtok.from_tiktoken_file(os.path.join(vocab_dir, f"{enc_name}.tiktoken"), enc_name)
        try:
            bench_pair(
                "tiktoken",
                enc_name,
                bt,
                tt.encode_ordinary,
                lambda docs, _tt=tt: _tt.encode_ordinary_batch(docs, num_threads=threads),
                texts,
                raw_bytes,
                batch_docs,
                batch_mib,
                iters,
                threads,
            )
        finally:
            bt.close()

    for enc_name, fname in HF_ENCODINGS:
        vpath = os.path.join(vocab_dir, fname)
        hf = tokenizers.Tokenizer.from_file(vpath)
        if hasattr(hf, "compile"):
            hf = hf.compile()
        bt = bloodtok.from_hf_json(vpath, enc_name)
        try:
            bench_pair(
                "tokenizers",
                enc_name,
                bt,
                lambda s, _hf=hf: _hf.encode(s, add_special_tokens=False).ids,
                lambda docs, _hf=hf: [e.ids for e in _hf.encode_batch(docs, add_special_tokens=False)],
                texts,
                raw_bytes,
                batch_docs,
                batch_mib,
                iters,
                threads,
            )
        finally:
            bt.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
