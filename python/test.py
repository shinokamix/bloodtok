"""Integration checks for the pulse_tok Python bindings."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
import unittest

import pulse_tok

ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / "tests"
EOT = "<|endoftext|>"
CASES = json.loads((TESTS / "mini_cases.json").read_bytes())


class PythonBindings(unittest.TestCase):
    def test_api(self):
        texts = [case["text"] for case in CASES]
        ids = [case["ids"] for case in CASES]
        loaders = [
            ("r50k_base", lambda: pulse_tok.from_tiktoken_file(TESTS / "mini.tiktoken", "r50k_base")),
            ("hf_auto", lambda: pulse_tok.from_hf_json(TESTS / "mini.json")),
        ]
        with self.assertRaises(ValueError):
            pulse_tok.from_tiktoken_file(TESTS / "mini.tiktoken", "unknown_encoding")
        for label, load in loaders:
            with self.subTest(label=label):
                enc = load()
                self.assertEqual(enc.eot_token, 50256)
                self.assertEqual(enc.special_tokens_set, {EOT})
                with self.assertRaises(ValueError):
                    enc.encode(EOT)
                self.assertEqual(enc.encode(EOT, disallowed_special=()), list(EOT.encode()))
                self.assertEqual(enc.encode(EOT, allowed_special="all"), [50256])
                self.assertEqual(enc.decode_bytes(range(256)), bytes(range(256)))
                for workers in (1, 8):
                    self.assertEqual(enc.encode_ordinary_batch(texts, num_threads=workers), ids)
                    self.assertEqual(enc.decode_batch(ids, num_threads=workers), texts)
                    self.assertEqual(
                        enc.encode_batch(texts + [EOT], allowed_special="all", num_threads=workers),
                        ids + [[50256]],
                    )
                for text, expected in zip(texts, ids):
                    self.assertEqual(enc.encode_ordinary(text), expected)
                    self.assertEqual(list(enc.encode_ordinary_array(text.encode())), expected)
                    self.assertEqual(enc.count_ordinary(text), len(expected))
                    self.assertEqual(enc.decode(expected), text)
                enc.clear_cache()
                self.assertEqual(enc.encode_ordinary("aabaa"), [256, 98, 256])
                for bad in (261, 50257, 0xFFFFFFFF):
                    with self.assertRaisesRegex(KeyError, str(bad)):
                        enc.decode_bytes([97, bad, 98])
                    self.assertEqual(enc.decode([97, 98]), "ab")

    def test_buffers_and_shared_vocab(self):
        enc = pulse_tok.from_tiktoken_file(TESTS / "mini.tiktoken", "cl100k_base")
        prefix = "<|fim_prefix|>"
        self.assertEqual(
            enc.encode(prefix + EOT, allowed_special={prefix}, disallowed_special=()),
            [100258, *EOT.encode()],
        )
        first = enc.encode_ordinary_array(b"hello world")
        second = enc.encode_ordinary_array(bytearray(b"z" * 20000))
        self.assertEqual(list(first), list(b"hello world"))
        self.assertEqual(enc.encode_ordinary_bytes(memoryview(b"hello world")), list(first))
        self.assertEqual(enc.encode_ordinary_bytes(memoryview(bytearray(b"a_b_c"))[::2]), list(b"abc"))
        self.assertEqual(enc.decode(second), "z" * 20000)

        with pulse_tok.from_hf_json(TESTS / "mini.json") as tmp_enc:
            self.assertEqual(tmp_enc.encode_ordinary("aabaa"), [256, 98, 256])
            with ThreadPoolExecutor(max_workers=2) as pool:
                self.assertEqual(list(pool.map(tmp_enc.encode_ordinary, ["aabaa", "aabaa"])), [[256, 98, 256]] * 2)
        with self.assertRaises(RuntimeError):
            tmp_enc.encode_ordinary("a")
        with self.assertRaises(RuntimeError):
            tmp_enc.decode_bytes([])

        def worker(tid):
            for i in range(50):
                text = f"Thread {tid} iter {i} Привет 🚀 "
                ids = enc.encode(text + EOT, allowed_special="all")
                self.assertEqual(ids, [*text.encode(), 100257])
                self.assertEqual(enc.decode(ids), text + EOT)
                if i == 25:
                    enc.clear_cache()

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(worker, range(8)))

    def test_hf_normalization_and_added_tokens(self):
        models = json.loads((TESTS / "pairs.json").read_bytes())
        for idx, model in enumerate(models):
            with self.subTest(model=idx), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "tokenizer.json"
                path.write_text(model["source"], encoding="utf-8")
                enc = pulse_tok.from_hf_json(path)
                for case in model["examples"]:
                    text = case["text"]
                    ids = case["ids"]
                    ordinary = case.get("ordinary", ids)
                    self.assertEqual(enc.encode_ordinary(text), ordinary)
                    self.assertEqual(enc.encode(text, allowed_special="all"), ids)
                    self.assertEqual(enc.decode(ids), case.get("decoded", text))


if __name__ == "__main__":
    unittest.main()
