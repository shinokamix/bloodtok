"""Offline byte-level contract for a built CLI and Python package."""

import base64
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import pulse_tok

CLI = Path(__file__).resolve().parents[1] / "pulse"
EOT = "<|endoftext|>"
# Single bytes have their own ID. Each merge doubles the length of a run of 'a'.
VOCAB = [(bytes([b]), b) for b in range(256)]
VOCAB += [(b"a" * (2**i), 255 + i) for i in range(1, 6)]
CASES = [
    ("", []),
    ("aabaa", [256, 98, 256]),
    ("Я\x00\r\n", [208, 175, 0, 13, 10]),
    ("a" * 31, [259, 258, 257, 256, 97]),
    ("a" * 64, [260, 260]),
    ("a" * 65, [260, 260, 97]),
]


def tiktoken_data(entries):
    return "".join(f"{base64.b64encode(raw).decode()} {rank}\n" for raw, rank in entries)


def hf_data(entries):
    # GPT-2 maps bytes outside its printable alphabet to consecutive code points.
    extra = iter(range(256, 512))
    alphabet = [
        chr(b) if 33 <= b <= 126 or 161 <= b <= 172 or b >= 174 else chr(next(extra))
        for b in range(256)
    ]
    vocab = {"".join(alphabet[b] for b in raw): rank for raw, rank in entries}
    return json.dumps({
        "added_tokens": [{
            "content": EOT, "id": 50256, "special": True, "normalized": True,
            "single_word": False, "lstrip": False, "rstrip": False,
        }],
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True},
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True},
        "model": {
            "type": "BPE",
            "vocab": {**vocab, EOT: 50256},
            "merges": [[part, part] for part in ("a", "aa", "aaaa", "a" * 8, "a" * 16)],
        },
    })


FORMATS = [
    ("r50k_base", ".tiktoken", tiktoken_data, pulse_tok.from_tiktoken_file),
    ("gpt2", ".json", hf_data, pulse_tok.from_hf_json),
]


class ByteLevelContract(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_token_ids(self):
        texts, expected = map(list, zip(*CASES))
        for name, suffix, serialize, load in FORMATS:
            path = self.root / ("vocab" + suffix)
            path.write_text(serialize(VOCAB), encoding="utf-8")
            with self.assertRaises(ValueError):
                load(path, "unknown_encoding")
            enc = load(path, name)
            with self.subTest(name=name):
                self.assertEqual(enc.encode_ordinary_batch(texts), expected)
                self.assertEqual(enc.decode_batch(expected), texts)
                self.assertEqual(enc.decode_bytes(range(256)), bytes(range(256)))
                self.assertEqual(enc.encode_ordinary(EOT), list(EOT.encode()))
                self.assertEqual(enc.encode(EOT, allowed_special="all"), [50256])
                self.assertEqual(enc.decode([50256]), EOT)
            for text, ids in CASES:
                with self.subTest(name=name, text=text):
                    self.assertEqual(enc.encode_ordinary(text), ids)
                    self.assertEqual(list(enc.encode_ordinary_array(text.encode())), ids)
                    self.assertEqual(enc.count_ordinary(text), len(ids))
                    self.assertEqual(enc.decode(ids), text)
                    encoded = subprocess.check_output([CLI, "encode", name, path], input=text.encode())
                    self.assertEqual(json.loads(encoded), ids)
                    decoded = subprocess.check_output([CLI, "decode", name, path, json.dumps(ids)])
                    self.assertEqual(decoded, text.encode())
            for bad in (261, 50257, 0xFFFFFFFF):
                with self.subTest(name=name, bad=bad):
                    with self.assertRaisesRegex(KeyError, str(bad)):
                        enc.decode_bytes([97, bad, 98])
                    self.assertEqual(enc.decode([97, 98]), "ab")

    def test_invalid_vocab(self):
        for name, suffix, serialize, load in FORMATS:
            path = self.root / ("bad" + suffix)
            for entries in ([], VOCAB[1:], VOCAB + [(b"ab", 97)], VOCAB + [(b"ab", 50256)]):
                with self.subTest(name=name, size=len(entries), tail=entries[-1:]):
                    path.write_text(serialize(entries), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        load(path, name)
        for raw in (b"a", b"aa", b"a" * 8, b"a" * 32):
            with self.subTest(duplicate=raw):
                path = self.root / "bad.tiktoken"
                path.write_text(tiktoken_data(VOCAB + [(raw, 261)]))
                with self.assertRaises(ValueError):
                    pulse_tok.from_tiktoken_file(path, "r50k_base")

    def test_cli_decode(self):
        path = self.root / "vocab.tiktoken"
        path.write_text(tiktoken_data(VOCAB))
        for raw, expected in [
            ("97, 98", b"ab"), (" [97, 98] ", b"ab"),
            ("[-1]", None), ("junk97", None), ("[97,261,98]", None),
            ("[97,]", None), ("4294967296", None), ("", None),
        ]:
            with self.subTest(raw=raw):
                result = subprocess.run([CLI, "decode", "r50k_base", path, raw], capture_output=True)
                self.assertEqual(result.returncode == 0, expected is not None, result.stderr)
                self.assertEqual(result.stdout, expected or b"")


if __name__ == "__main__":
    unittest.main()
