#!/usr/bin/env python3
"""Compare Pulse with tiktoken and HF on real vocabularies and tokbench corpora."""

import os
import sys
import threading

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))

import pulse_tok
import tiktoken
from tokenizers import Tokenizer

VOCAB_DIR = os.path.join(ROOT, "bench", "vocabs")
TOKBENCH_DIR = os.path.join(ROOT, "bench", "corpora", "tokbench")
CORPORA = ["english.txt", "agentic-swe.txt", "russian.txt", "chinese.txt"]

EDGE_CASES = [
    "", " ", "  ", "   ", "\n", "\r\n", "\r\n\r\n", "   \n   ", "   a", "   a   ", "a   b",
    "a\t\tb\r\nc", "hello world", "Hello, World!",
    "don't won't I've we'll they're he'd I'm",
    "DON'T WON'T I'VE WE'LL THEY'RE HE'D I'M",
    "Don't Can't 's 't 're 've 'm 'll 'd 'S 'T 'RE 'VE 'M 'LL 'D",
    "1 12 123 1234 12345 123456 1234567890 3.14159 -42 +0xFF",
    "CamelCase PascalCase XMLHttpRequest iPhone getURL2Id HTTPServer2",
    "foo_bar_baz __init__ a->b a::b x+=1 // comment\n/* block */\n",
    "https://github.com/anomalyco/blood/blob/dev/README.md?a=1&b=2#top",
    "a/b/c///d\n/e\r\n/f",
    " !\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~",
    "Привет, мир! Как дела? Ёжик съел ещё этих мягких французских булок, да выпей чаю.",
    "ПРОПИСНЫЕ Слова СмешанныйРегистр ёлка ЁЛКА 12345",
    "東京タワーと京都の寺院。人工智能与机器学习。한국어 테스트입니다.",
    " 亚洲AV", "无码AV", " 天天中彩票APP", "亚洲AV", "A\u0301B", "A\u0301Ba", "\u0301AB",
    "مرحبا بالعالم ١٢٣٤ שלום עולם नमस्ते दुनिया e\u0301 a\u0308",
    "🚀🔥🩸⚡👨‍👩‍👧‍👦🇺🇸✨🎉",
    '{"key": "value", "nums": [1, 22, 333, 4444], "nested": {"ok": true, "nil": null}}',
    " " * 128 + "end", "a" * 200, "Привет" * 50, "0123456789" * 25,
    "<|endoftext|>hello<|endoftext|>",
    "prefix <|fim_prefix|> mid <|fim_middle|> suf <|fim_suffix|> <|endofprompt|>",
    "<|endoftex <|endoftext|><|endofprompt|>",
    "\x00\x01\x02\x07\x08\x0b\x0c\x1f\x7f",
]


def verify_python_contract():
    enc = pulse_tok.from_tiktoken_file(os.path.join(VOCAB_DIR, "cl100k_base.tiktoken"), "cl100k_base")
    tt = tiktoken.get_encoding("cl100k_base")

    # 1. Default disallowed_special raises ValueError (prevents prompt injection)
    try:
        enc.encode("hi <|endoftext|> there")
        raise AssertionError("Expected ValueError on disallowed <|endoftext|>")
    except ValueError:
        pass

    # 2. disallowed_special=() encodes as ordinary text
    assert enc.encode("hi <|endoftext|>", disallowed_special=()) == tt.encode("hi <|endoftext|>", disallowed_special=())

    # 3. Subset allowed_special only allows that token
    s = "<|fim_prefix|>x<|endoftext|>"
    assert enc.encode(s, allowed_special={"<|fim_prefix|>"}, disallowed_special=()) == tt.encode(
        s, allowed_special={"<|fim_prefix|>"}, disallowed_special=()
    )
    assert enc.encode(s, allowed_special="all") == tt.encode(s, allowed_special="all")

    # 4. Copy-safe encode_ordinary_array (no silent overwrite!)
    a1 = enc.encode_ordinary_array(b"hello world")
    a2 = enc.encode_ordinary_array(bytearray(b"goodbye universe"))
    assert list(a1) == tt.encode_ordinary("hello world")
    assert list(a2) == tt.encode_ordinary("goodbye universe")
    assert enc.encode_ordinary_bytes(memoryview(b"hello world")) == list(a1)

    # 5. Concurrent worker thread safety (8 threads x 50 iterations)
    errors = []

    def worker(tid: int):
        try:
            for k in range(50):
                txt = f"Thread {tid} iter {k}: Привет 🚀 <|endoftext|>"
                ids = enc.encode(txt, allowed_special="all")
                assert ids == tt.encode(txt, allowed_special="all")
                assert enc.decode(ids) == txt
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, f"Thread safety failed: {errors}"
    print("[Python API contract + 8-thread stress] PASS")


def verify_vocabulary(pt, tt):
    """Check all IDs, including reserved gaps, special tokens and incomplete UTF-8."""
    assert pt.n_vocab == tt.n_vocab
    gaps = 0
    for tid in range(tt.n_vocab):
        try:
            raw = tt.decode_single_token_bytes(tid)
        except KeyError:
            gaps += 1
            try:
                pt.decode_bytes([tid])
            except KeyError:
                continue
            raise AssertionError(f"{tt.name} accepted reserved ID {tid}")
        assert pt.decode_bytes([tid]) == raw, f"{tt.name} decoded ID {tid} incorrectly"
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            continue
        assert pt.encode_ordinary(text) == tt.encode_ordinary(text), f"{tt.name} ID {tid}: {text!r}"
    print(f"[{tt.name}] checked {tt.n_vocab:,} IDs including {gaps} gaps")


def verify_corpora(pt, reference, corpora):
    for filename, text in corpora.items():
        expected = reference(text)
        actual = pt.encode_ordinary(text)
        if actual == expected:
            continue
        for index, (want, got) in enumerate(zip(expected, actual)):
            if want != got:
                raise AssertionError(f"{pt.name}/{filename} token {index}: expected {want}, got {got}")
        raise AssertionError(f"{pt.name}/{filename} length: expected {len(expected)}, got {len(actual)}")
    print(f"[{pt.name}] matched {len(corpora)} corpora")


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable reference checks")
    verify_python_contract()

    # Load all 4 official 5 MB tokbench-corpora fixtures
    corpus_texts = {}
    for c in CORPORA:
        with open(os.path.join(TOKBENCH_DIR, c), "r", encoding="utf-8", newline="") as f:
            corpus_texts[c] = f.read()

    # OpenAI .tiktoken encodings
    for enc_name in ("cl100k_base", "o200k_base", "r50k_base", "p50k_base", "p50k_edit"):
        tt = tiktoken.get_encoding(enc_name)
        vocab = "p50k_base" if enc_name == "p50k_edit" else enc_name
        pt = pulse_tok.from_tiktoken_file(os.path.join(VOCAB_DIR, f"{vocab}.tiktoken"), enc_name)
        verify_vocabulary(pt, tt)
        for idx, text in enumerate(EDGE_CASES):
            assert pt.encode_ordinary(text) == tt.encode_ordinary(text), f"{enc_name} ordinary edge #{idx}: {text!r}"
            expected = tt.encode(text, allowed_special="all")
            assert pt.encode(text, allowed_special="all") == expected, f"{enc_name} special edge #{idx}: {text!r}"
            assert pt.decode(expected) == text, f"{enc_name} decode edge #{idx}: {text!r}"
            assert pt.decode(pt.encode_ordinary(text)) == text
        verify_corpora(pt, tt.encode_ordinary, corpus_texts)

    # Hugging Face tokenizer.json ByteLevel BPE encodings (gpt2 & qwen2.5)
    for hf_name, vfile in [("gpt2", "gpt2_tokenizer.json"), ("qwen2.5", "qwen25_tokenizer.json")]:
        vpath = os.path.join(VOCAB_DIR, vfile)
        hf = Tokenizer.from_file(vpath).compile()
        pt = pulse_tok.from_hf_json(vpath, hf_name)
        verify_corpora(pt, lambda text: list(hf.encode(text, add_special_tokens=False).ids), corpus_texts)

    print("\nAll reference comparisons passed.")


if __name__ == "__main__":
    main()
