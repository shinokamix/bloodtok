"""Thread-safe, drop-in Python bindings for `bloodtok` (pure-Blood, zero-unsafe BPE tokenizer).

Usage:
    import bloodtok as tiktoken
    enc = tiktoken.encoding_for_model("gpt-4o")
    ids = enc.encode("hello world")
    assert enc.decode(ids) == "hello world"
"""

from __future__ import annotations

import array
import ctypes
import hashlib
import os
import re
import tempfile
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Collection, Dict, FrozenSet, Iterable, List, Literal, Optional, Sequence, Set, Tuple, Union

__all__ = [
    "Encoding",
    "encoding_for_model",
    "from_hf_json",
    "from_tiktoken_file",
    "get_encoding",
]

_STATUS_OK = 0
_STATUS_INVALID_HANDLE = -1
_STATUS_BUFFER_TOO_SMALL = -2
_STATUS_INVALID_ARG = -3
_STATUS_UNKNOWN_TOKEN = -4
_STATUS_BUSY = -5
_STATUS_BAD_FORMAT = -6
_STATUS_INVALID_BASE64 = -7
_STATUS_INVALID_RANK = -8
_STATUS_UNKNOWN_ENCODING = -9
_STATUS_ALLOC_FAILED = -10

_LOAD_ERROR_MESSAGES: Dict[int, str] = {
    _STATUS_BAD_FORMAT: "malformed vocabulary or unsupported tokenizer configuration",
    _STATUS_INVALID_BASE64: "invalid base64 entry in tiktoken vocabulary",
    _STATUS_INVALID_RANK: "invalid or duplicate token rank",
    _STATUS_UNKNOWN_ENCODING: "unknown encoding name",
    _STATUS_ALLOC_FAILED: "handle table full or out of memory",
}

# Official OpenAI .tiktoken URLs and pinned SHA-256 digests.
# Special token metadata is read directly from the loaded Blood vocabulary.
_OFFICIAL_VOCABS: Dict[str, Tuple[str, str]] = {
    "cl100k_base": (
        "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken",
        "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7",
    ),
    "o200k_base": (
        "https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken",
        "446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d",
    ),
    "r50k_base": (
        "https://openaipublic.blob.core.windows.net/encodings/r50k_base.tiktoken",
        "306cd27f03c1a714eca7108e03d66b7dc042abe8c258b44c199a7ed9838dd930",
    ),
    "p50k_base": (
        "https://openaipublic.blob.core.windows.net/encodings/p50k_base.tiktoken",
        "94b5ca7dff4d00767bc256fdd1b27e5b17361d7b8a5f968547f9f23eb70d2069",
    ),
    "p50k_edit": (
        "https://openaipublic.blob.core.windows.net/encodings/p50k_base.tiktoken",
        "94b5ca7dff4d00767bc256fdd1b27e5b17361d7b8a5f968547f9f23eb70d2069",
    ),
}

_MODEL_PREFIX_TO_ENCODING = (
    ("gpt-4o", "o200k_base"),
    ("gpt-4.1", "o200k_base"),
    ("gpt-4.5", "o200k_base"),
    ("gpt-5", "o200k_base"),
    ("o1", "o200k_base"),
    ("o3", "o200k_base"),
    ("o4", "o200k_base"),
    ("gpt-4", "cl100k_base"),
    ("gpt-3.5", "cl100k_base"),
    ("text-embedding-3", "cl100k_base"),
    ("text-embedding-ada", "cl100k_base"),
    ("gpt-2", "r50k_base"),
    ("gpt2", "r50k_base"),
)


def _find_library() -> str:
    env = os.environ.get("BLOODTOK_LIB_PATH")
    if env and os.path.exists(env):
        return env
    here = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.dirname(os.path.dirname(here))
    candidates = [
        os.path.join(here, "libbloodtok.so"),
        os.path.join(here, "libbloodtok.dylib"),
        os.path.join(repo_root, "libbloodtok.so"),
        os.path.join(repo_root, "libbloodtok.dylib"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(
        "Could not locate bundled libbloodtok.so / libbloodtok.dylib. "
        "Install a platform wheel from GitHub Releases or build with: "
        "blood build bloodtok_ffi --emit cdylib --opt 3 --lto full -o libbloodtok.so"
    )


def _load_cdll() -> ctypes.CDLL:
    lib = ctypes.CDLL(_find_library())
    u8_p = ctypes.POINTER(ctypes.c_uint8)
    u32_p = ctypes.POINTER(ctypes.c_uint32)
    u64_p = ctypes.POINTER(ctypes.c_uint64)
    u32, u64, sz, i32, i64, vp, cp = (
        ctypes.c_uint32, ctypes.c_uint64, ctypes.c_size_t,
        ctypes.c_int32, ctypes.c_int64, ctypes.c_void_p, ctypes.c_char_p,
    )
    sigs = (
        ("bloodtok_vocab_load", [vp, sz, cp, sz, u32, u64_p, sz], i32),
        ("bloodtok_vocab_free", [u64], i32),
        ("bloodtok_vocab_n_vocab", [u64], i64),
        ("bloodtok_vocab_added_count", [u64], i64),
        ("bloodtok_vocab_added_token", [u64, u64, u8_p, sz, u64_p, sz, u32_p, sz, u32_p, sz], i32),
        ("bloodtok_encoder_new", [u64, u64_p, sz], i32),
        ("bloodtok_encoder_free", [u64], i32),
        ("bloodtok_encoder_clear_cache", [u64], i32),
        ("bloodtok_encoder_encode", [u64, vp, sz, u32, u32_p, sz, u64_p, sz], i32),
        ("bloodtok_encoder_copy_last_tokens", [u64, u32_p, sz, u64_p, sz], i32),
        ("bloodtok_encoder_count", [u64, vp, sz, u64_p, sz], i32),
        ("bloodtok_encoder_decode", [u64, u32_p, sz, u8_p, sz, u64_p, sz], i32),
        ("bloodtok_encoder_copy_last_bytes", [u64, u8_p, sz, u64_p, sz], i32),
    )
    for name, argtypes, restype in sigs:
        fn = getattr(lib, name)
        fn.argtypes = argtypes
        fn.restype = restype
    return lib


_LIB: Optional[ctypes.CDLL] = None
_LIB_LOCK = threading.Lock()


def _lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        with _LIB_LOCK:
            if _LIB is None:
                _LIB = _load_cdll()
    return _LIB


def _bytes_ptr(buf: Union[bytes, bytearray, memoryview]) -> Tuple[int, int, object]:
    """Extracts a C pointer and byte length from any contiguous bytes-like object."""
    if isinstance(buf, bytes):
        if len(buf) == 0:
            return 0, 0, buf
        return ctypes.cast(ctypes.c_char_p(buf), ctypes.c_void_p).value or 0, len(buf), buf
    mv = memoryview(buf)
    if mv.nbytes == 0:
        return 0, 0, mv
    if not mv.c_contiguous or mv.readonly:
        b = mv.tobytes()
        return ctypes.cast(ctypes.c_char_p(b), ctypes.c_void_p).value or 0, len(b), b
    mv_b = mv.cast("B")
    arr = (ctypes.c_uint8 * len(mv_b)).from_buffer(mv_b)
    return ctypes.addressof(arr), len(mv_b), arr


def _check_status(status: int, op: str) -> None:
    if status == _STATUS_OK:
        return
    if status == _STATUS_INVALID_HANDLE:
        raise RuntimeError(f"{op}: invalid or freed bloodtok handle")
    if status == _STATUS_BUSY:
        raise RuntimeError(f"{op}: bloodtok handle is busy on another thread")
    if status == _STATUS_INVALID_ARG:
        raise ValueError(f"{op}: invalid FFI argument")
    if status == _STATUS_ALLOC_FAILED:
        raise MemoryError(f"{op}: failed to allocate bloodtok handle")
    raise RuntimeError(f"{op}: unexpected FFI status {status}")


def _read_added_tokens(vocab_handle: int) -> Tuple[Dict[str, int], Dict[str, int]]:
    lib = _lib()
    count = int(lib.bloodtok_vocab_added_count(vocab_handle))
    if count < 0:
        raise RuntimeError("bloodtok_vocab_added_count: invalid bloodtok vocab handle")
    specials: Dict[str, int] = {}
    ordinary: Dict[str, int] = {}
    cap = 128
    buf = (ctypes.c_uint8 * cap)()
    out_len = (ctypes.c_uint64 * 1)()
    out_id = (ctypes.c_uint32 * 1)()
    out_special = (ctypes.c_uint32 * 1)()
    for idx in range(count):
        st = lib.bloodtok_vocab_added_token(
            vocab_handle, idx, buf, cap, out_len, 1, out_id, 1, out_special, 1
        )
        if st == _STATUS_BUFFER_TOO_SMALL:
            cap = max(int(out_len[0]), cap * 2)
            buf = (ctypes.c_uint8 * cap)()
            st = lib.bloodtok_vocab_added_token(
                vocab_handle, idx, buf, cap, out_len, 1, out_id, 1, out_special, 1
            )
        _check_status(st, "bloodtok_vocab_added_token")
        text = bytes(memoryview(buf)[: int(out_len[0])]).decode("utf-8")
        if out_special[0]:
            specials[text] = int(out_id[0])
        else:
            ordinary[text] = int(out_id[0])
    return specials, ordinary


class _ThreadEncoder:
    """Per-thread Blood encoder handle and reusable FFI scratch buffers."""

    __slots__ = ("handle", "cache_gen", "tok_cap", "tok_buf", "byte_cap", "byte_buf", "out_len")

    def __init__(self, vocab_handle: int, cache_gen: int):
        out_handle = (ctypes.c_uint64 * 1)()
        st = _lib().bloodtok_encoder_new(vocab_handle, out_handle, 1)
        _check_status(st, "bloodtok_encoder_new")
        self.handle = int(out_handle[0])
        self.cache_gen = cache_gen
        self.tok_cap = 4096
        self.tok_buf = (ctypes.c_uint32 * self.tok_cap)()
        self.byte_cap = 16384
        self.byte_buf = (ctypes.c_uint8 * self.byte_cap)()
        self.out_len = (ctypes.c_uint64 * 1)()

    def __del__(self):
        h = getattr(self, "handle", 0)
        if h:
            self.handle = 0
            try:
                _lib().bloodtok_encoder_free(h)
            except Exception:
                pass

    def ensure_tok_buf(self, needed: int) -> None:
        if needed > self.tok_cap:
            new_cap = max(needed, self.tok_cap * 2)
            self.tok_buf = (ctypes.c_uint32 * new_cap)()
            self.tok_cap = new_cap

    def ensure_byte_buf(self, needed: int) -> None:
        if needed > self.byte_cap:
            new_cap = max(needed, self.byte_cap * 2)
            self.byte_buf = (ctypes.c_uint8 * new_cap)()
            self.byte_cap = new_cap


class Encoding:
    """Thread-safe, drop-in tiktoken-compatible Encoding backed by Blood's `libbloodtok.so`.

    Shares one immutable Blood vocabulary across all threads while giving each thread
    its own lock-free Blood encoder handle and output buffers.
    """

    def __init__(self, name: str, vocab_handle: int):
        if vocab_handle == 0:
            raise ValueError(f"Failed to load vocabulary for {name!r}")
        self.name = name
        self._vocab_handle = vocab_handle
        self._local = threading.local()
        self._cache_gen = 0
        self._lock = threading.Lock()
        self._n_vocab = int(_lib().bloodtok_vocab_n_vocab(vocab_handle))
        if self._n_vocab < 0:
            raise RuntimeError("Invalid bloodtok vocabulary handle")
        specials, ordinary = _read_added_tokens(vocab_handle)
        self._special_tokens: Dict[str, int] = specials
        self._ordinary_added: Dict[str, int] = ordinary
        self._eot_token: Optional[int] = specials.get("<|endoftext|>")
        self._regex_cache: Dict[FrozenSet[str], re.Pattern[str]] = {}

    def close(self) -> None:
        """Releases the vocabulary handle and the current thread's encoder handle."""
        enc: Optional[_ThreadEncoder] = getattr(self._local, "enc", None)
        if enc is not None:
            self._local.enc = None
            h_enc = enc.handle
            if h_enc:
                enc.handle = 0
                _lib().bloodtok_encoder_free(h_enc)
        with self._lock:
            h = self._vocab_handle
            if h:
                self._vocab_handle = 0
                _lib().bloodtok_vocab_free(h)

    def __enter__(self) -> "Encoding":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self):
        h = getattr(self, "_vocab_handle", 0)
        if h:
            self._vocab_handle = 0
            try:
                _lib().bloodtok_vocab_free(h)
            except Exception:
                pass

    @property
    def n_vocab(self) -> int:
        return self._n_vocab

    @property
    def eot_token(self) -> Optional[int]:
        return self._eot_token

    @property
    def special_tokens_set(self) -> Set[str]:
        return set(self._special_tokens.keys())

    def clear_cache(self) -> None:
        """Clears the current thread's L2 cache immediately and marks other threads to clear on next use."""
        with self._lock:
            self._cache_gen += 1
            gen = self._cache_gen
        enc: Optional[_ThreadEncoder] = getattr(self._local, "enc", None)
        if enc is not None:
            st = _lib().bloodtok_encoder_clear_cache(enc.handle)
            _check_status(st, "bloodtok_encoder_clear_cache")
            enc.cache_gen = gen

    def _encoder(self) -> _ThreadEncoder:
        enc: Optional[_ThreadEncoder] = getattr(self._local, "enc", None)
        with self._lock:
            if self._vocab_handle == 0:
                closed = True
                gen = 0
            else:
                closed = False
                gen = self._cache_gen
                if enc is None:
                    enc = _ThreadEncoder(self._vocab_handle, gen)
                    self._local.enc = enc
        if closed:
            if enc is not None:
                self._local.enc = None
                h_enc = enc.handle
                if h_enc:
                    enc.handle = 0
                    _lib().bloodtok_encoder_free(h_enc)
            raise RuntimeError("Encoding has been closed")
        assert enc is not None
        if enc.cache_gen != gen:
            st = _lib().bloodtok_encoder_clear_cache(enc.handle)
            _check_status(st, "bloodtok_encoder_clear_cache")
            enc.cache_gen = gen
        return enc

    def _compiled_pattern(self, tokens: Iterable[str]) -> re.Pattern[str]:
        key = frozenset(tokens)
        pat = self._regex_cache.get(key)
        if pat is None:
            compiled = re.compile("|".join(re.escape(s) for s in sorted(key, key=len, reverse=True)))
            with self._lock:
                pat = self._regex_cache.setdefault(key, compiled)
        return pat

    def _encode_raw(self, enc: _ThreadEncoder, raw: Union[bytes, bytearray, memoryview], with_special: bool) -> int:
        lib = _lib()
        ptr, length, _keep = _bytes_ptr(raw)
        st = lib.bloodtok_encoder_encode(
            enc.handle, ptr, length, 1 if with_special else 0, enc.tok_buf, enc.tok_cap, enc.out_len, 1
        )
        if st == _STATUS_BUFFER_TOO_SMALL:
            needed = int(enc.out_len[0])
            enc.ensure_tok_buf(needed)
            st = lib.bloodtok_encoder_copy_last_tokens(enc.handle, enc.tok_buf, enc.tok_cap, enc.out_len, 1)
        _check_status(st, "bloodtok_encoder_encode")
        return int(enc.out_len[0])

    def encode_ordinary(self, text: str) -> List[int]:
        return self.encode_ordinary_bytes(text.encode("utf-8"))

    def encode_ordinary_bytes(self, raw: Union[bytes, bytearray, memoryview]) -> List[int]:
        enc = self._encoder()
        n = self._encode_raw(enc, raw, with_special=False)
        return enc.tok_buf[:n]

    def encode_ordinary_array(self, raw: Union[bytes, bytearray, memoryview]) -> array.array:
        """Returns a copy-safe `array.array('I')` of uint32 token IDs (avoids Python int boxing)."""
        enc = self._encoder()
        n = self._encode_raw(enc, raw, with_special=False)
        out = array.array("I")
        out.frombytes(memoryview(enc.tok_buf).cast("B")[: n * 4])
        return out

    def count_ordinary(self, text: str) -> int:
        return self.count_ordinary_bytes(text.encode("utf-8"))

    def count_ordinary_bytes(self, raw: Union[bytes, bytearray, memoryview]) -> int:
        enc = self._encoder()
        ptr, length, _keep = _bytes_ptr(raw)
        st = _lib().bloodtok_encoder_count(enc.handle, ptr, length, enc.out_len, 1)
        _check_status(st, "bloodtok_encoder_count")
        return int(enc.out_len[0])

    def encode(
        self,
        text: str,
        *,
        allowed_special: Union[Literal["all"], Collection[str]] = frozenset(),
        disallowed_special: Union[Literal["all"], Collection[str]] = "all",
    ) -> List[int]:
        """Encodes `text` following OpenAI `tiktoken`'s `allowed_special` / `disallowed_special` contract."""
        if allowed_special == "all":
            allowed: Set[str] = set(self._special_tokens.keys())
        else:
            allowed = set(allowed_special)

        if disallowed_special == "all":
            disallowed = set(self._special_tokens.keys()) - allowed
        else:
            disallowed = set(disallowed_special)

        if disallowed:
            m = self._compiled_pattern(disallowed).search(text)
            if m:
                raise ValueError(
                    f"Encountered text corresponding to disallowed special token {m.group(0)!r}.\n"
                    "If you want this text to be encoded as a special token, pass it to `allowed_special`, "
                    "e.g. `allowed_special={...}` or `allowed_special='all'`.\n"
                    "If you want this text to be encoded as normal text, disable the check by passing "
                    "`disallowed_special=()`."
                )

        if not allowed or not self._special_tokens:
            return self.encode_ordinary(text)

        # Fast path: all configured special tokens are allowed -> handle entirely inside Blood FFI.
        if allowed >= set(self._special_tokens.keys()):
            enc = self._encoder()
            n = self._encode_raw(enc, text.encode("utf-8"), with_special=True)
            return enc.tok_buf[:n]

        # Subset of special tokens allowed -> split longest-match in Python (including ordinary added tokens), encode spans in Blood.
        allowed_map = {s: self._special_tokens[s] for s in allowed if s in self._special_tokens}
        if not allowed_map:
            return self.encode_ordinary(text)
        active_map = {**self._ordinary_added, **allowed_map}
        pat = self._compiled_pattern(active_map.keys())
        out: List[int] = []
        pos = 0
        for m in pat.finditer(text):
            if m.start() > pos:
                out.extend(self.encode_ordinary(text[pos : m.start()]))
            out.append(active_map[m.group(0)])
            pos = m.end()
        if pos < len(text):
            out.extend(self.encode_ordinary(text[pos:]))
        return out

    def encode_ordinary_batch(self, texts: Sequence[str], *, num_threads: int = 8) -> List[List[int]]:
        return _map_batch(self.encode_ordinary, texts, num_threads)

    def encode_batch(
        self,
        texts: Sequence[str],
        *,
        num_threads: int = 8,
        allowed_special: Union[Literal["all"], Collection[str]] = frozenset(),
        disallowed_special: Union[Literal["all"], Collection[str]] = "all",
    ) -> List[List[int]]:
        return _map_batch(
            lambda t: self.encode(t, allowed_special=allowed_special, disallowed_special=disallowed_special),
            texts,
            num_threads,
        )

    def decode_bytes(self, tokens: Iterable[int]) -> bytes:
        enc = self._encoder()
        tok_list = tokens if isinstance(tokens, (list, tuple)) else list(tokens)
        n_toks = len(tok_list)
        if n_toks == 0:
            return b""
        for t in tok_list:
            if t < 0 or t > 0xFFFF_FFFF:
                raise ValueError(f"Token ID out of uint32 range: {t}")
        arr = (ctypes.c_uint32 * n_toks)(*tok_list)
        lib = _lib()
        st = lib.bloodtok_encoder_decode(enc.handle, arr, n_toks, enc.byte_buf, enc.byte_cap, enc.out_len, 1)
        if st == _STATUS_BUFFER_TOO_SMALL:
            needed = int(enc.out_len[0])
            enc.ensure_byte_buf(needed)
            st = lib.bloodtok_encoder_copy_last_bytes(enc.handle, enc.byte_buf, enc.byte_cap, enc.out_len, 1)
        if st == _STATUS_UNKNOWN_TOKEN:
            raise KeyError(f"Invalid token for decoding: {enc.out_len[0]}")
        _check_status(st, "bloodtok_encoder_decode")
        n = int(enc.out_len[0])
        return bytes(memoryview(enc.byte_buf)[:n])

    def decode(self, tokens: Iterable[int], errors: str = "replace") -> str:
        return self.decode_bytes(tokens).decode("utf-8", errors=errors)

    def decode_batch(
        self, batch: Sequence[Iterable[int]], *, errors: str = "replace", num_threads: int = 8
    ) -> List[str]:
        return _map_batch(lambda toks: self.decode(toks, errors=errors), batch, num_threads)


def _map_batch(fn, items: Sequence, num_threads: int) -> list:
    if num_threads <= 1 or len(items) <= 1:
        return [fn(x) for x in items]
    with ThreadPoolExecutor(max_workers=num_threads) as pool:
        return list(pool.map(fn, items))


def _download_verified(url: str, expected_sha256: str, dest: str) -> None:
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=os.path.dirname(dest), prefix=".tmp_vocab_")
    try:
        with os.fdopen(fd, "wb") as out_f, urllib.request.urlopen(url, timeout=60) as resp:
            h = hashlib.sha256()
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                h.update(chunk)
                out_f.write(chunk)
        actual = h.hexdigest()
        if actual != expected_sha256:
            raise ValueError(f"SHA-256 mismatch for {url}: expected {expected_sha256}, got {actual}")
        os.replace(tmp_path, dest)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def _load_vocab(data: bytes, name: str, *, hf_json: bool) -> int:
    encoding = b"" if hf_json else name.encode("utf-8")
    out_handle = (ctypes.c_uint64 * 1)()
    st = _lib().bloodtok_vocab_load(
        data, len(data), encoding, len(encoding), 1 if hf_json else 0, out_handle, 1
    )
    if st != _STATUS_OK:
        reason = _LOAD_ERROR_MESSAGES.get(st, f"FFI status {st}")
        raise ValueError(f"Failed to load vocabulary for {name!r}: {reason}")
    return int(out_handle[0])


def from_tiktoken_file(path: Union[str, os.PathLike[str]], name: str = "cl100k_base") -> Encoding:
    with open(path, "rb") as f:
        handle = _load_vocab(f.read(), name, hf_json=False)
    return Encoding(name, handle)


def from_hf_json(path: Union[str, os.PathLike[str]], name: Optional[str] = None) -> Encoding:
    label = name or os.path.basename(os.fspath(path))
    with open(path, "rb") as f:
        handle = _load_vocab(f.read(), label, hf_json=True)
    return Encoding(label, handle)


def get_encoding(name: str, cache_dir: Optional[str] = None) -> Encoding:
    meta = _OFFICIAL_VOCABS.get(name)
    if meta is None:
        raise ValueError(f"Unknown OpenAI encoding {name!r}; expected one of {sorted(_OFFICIAL_VOCABS)}")
    url, expected_sha = meta
    here = os.path.dirname(os.path.abspath(__file__))
    vocab_file = os.path.basename(url)
    local_vocab = os.path.join(os.path.dirname(os.path.dirname(here)), "data", "vocabs", vocab_file)
    if os.path.exists(local_vocab):
        return from_tiktoken_file(local_vocab, name)
    cdir = cache_dir or os.path.join(os.path.expanduser("~"), ".cache", "bloodtok")
    cached = os.path.join(cdir, vocab_file)
    if not os.path.exists(cached):
        _download_verified(url, expected_sha, cached)
    return from_tiktoken_file(cached, name)


def encoding_for_model(model_name: str, cache_dir: Optional[str] = None) -> Encoding:
    for prefix, enc_name in _MODEL_PREFIX_TO_ENCODING:
        if model_name.startswith(prefix):
            return get_encoding(enc_name, cache_dir=cache_dir)
    raise KeyError(
        f"Could not automatically map {model_name!r} to an encoding. "
        "Use get_encoding() or from_hf_json()."
    )
