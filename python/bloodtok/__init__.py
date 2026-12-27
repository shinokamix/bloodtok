"""Thin, thread-safe ctypes wrapper over the pure-Blood `bloodtok` native library."""

from __future__ import annotations

import array
import ctypes
import os
import tempfile
import threading
import urllib.request
from typing import Collection, Dict, Iterable, List, Literal, Optional, Sequence, Set, Tuple, Union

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
_STATUS_CHECKSUM_MISMATCH = -11
_STATUS_IO_ERROR = -12
_STATUS_DISALLOWED_SPECIAL = -13

_LOAD_ERRORS: Dict[int, str] = {
    _STATUS_INVALID_ARG: "invalid UTF-8 path or FFI argument",
    _STATUS_BAD_FORMAT: "malformed vocabulary or unsupported tokenizer configuration",
    _STATUS_INVALID_BASE64: "invalid base64 entry in tiktoken vocabulary",
    _STATUS_INVALID_RANK: "invalid or duplicate token rank",
    _STATUS_UNKNOWN_ENCODING: "unknown encoding name",
    _STATUS_ALLOC_FAILED: "handle table full or out of memory",
    _STATUS_CHECKSUM_MISMATCH: "SHA-256 checksum mismatch",
}

_LIB: Optional[ctypes.CDLL] = None
_LIB_LOCK = threading.Lock()
_EMPTY_U64 = (ctypes.c_uint64 * 1)(0)
_U32_TYPECODE = "I" if array.array("I").itemsize == 4 else "L"


def _find_library() -> str:
    env = os.environ.get("BLOODTOK_LIB_PATH")
    if env and os.path.exists(env):
        return env
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(os.path.dirname(here))
    for path in (
        os.path.join(here, "libbloodtok.so"),
        os.path.join(here, "libbloodtok.dylib"),
        os.path.join(root, "libbloodtok.so"),
        os.path.join(root, "libbloodtok.dylib"),
    ):
        if os.path.exists(path):
            return path
    raise FileNotFoundError(
        "Could not locate libbloodtok.so / libbloodtok.dylib. "
        "Install a platform wheel or build with: "
        "blood build bloodtok_ffi --emit cdylib --opt 3 --lto full -o libbloodtok.so"
    )


def _lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        with _LIB_LOCK:
            if _LIB is None:
                lib = ctypes.CDLL(_find_library())
                u8_p = ctypes.POINTER(ctypes.c_uint8)
                u32_p = ctypes.POINTER(ctypes.c_uint32)
                u64_p = ctypes.POINTER(ctypes.c_uint64)
                u32, u64, sz, i32, i64, vp = (
                    ctypes.c_uint32, ctypes.c_uint64, ctypes.c_size_t,
                    ctypes.c_int32, ctypes.c_int64, ctypes.c_void_p,
                )
                for name, argtypes, restype in (
                    ("bloodtok_encoding_for_model", [vp, sz, u8_p, sz, u64_p, sz], i32),
                    ("bloodtok_official_encoding_info", [vp, sz, u8_p, sz, u64_p, sz, u8_p, sz, u64_p, sz], i32),
                    ("bloodtok_vocab_load_file", [vp, sz, vp, sz, u32, u64_p, sz], i32),
                    ("bloodtok_vocab_free", [u64], i32),
                    ("bloodtok_vocab_n_vocab", [u64], i64),
                    ("bloodtok_vocab_added_count", [u64], i64),
                    ("bloodtok_vocab_added_token", [u64, u64, u8_p, sz, u64_p, sz, u32_p, sz, u32_p, sz], i32),
                    ("bloodtok_encoder_new", [u64, u64_p, sz], i32),
                    ("bloodtok_encoder_free", [u64], i32),
                    ("bloodtok_encoder_clear_cache", [u64], i32),
                    ("bloodtok_encoder_encode", [u64, vp, sz, u32, vp, sz, u64_p, sz, u32, vp, sz, u64_p, sz, u32_p, sz, u64_p, sz], i32),
                    ("bloodtok_encoder_encode_batch", [u64, vp, sz, u64_p, sz, u32, vp, sz, u64_p, sz, u32, vp, sz, u64_p, sz, u64, u32_p, sz, u64_p, sz, u64_p, sz], i32),
                    ("bloodtok_encoder_copy_last_tokens", [u64, u32_p, sz, u64_p, sz], i32),
                    ("bloodtok_encoder_count", [u64, vp, sz, u32, vp, sz, u64_p, sz, u32, vp, sz, u64_p, sz, u64_p, sz], i32),
                    ("bloodtok_encoder_decode", [u64, u32_p, sz, u8_p, sz, u64_p, sz], i32),
                    ("bloodtok_encoder_decode_batch", [u64, u32_p, sz, u64_p, sz, u64, u8_p, sz, u64_p, sz, u64_p, sz], i32),
                    ("bloodtok_encoder_copy_last_bytes", [u64, u8_p, sz, u64_p, sz], i32),
                ):
                    fn = getattr(lib, name)
                    fn.argtypes = argtypes
                    fn.restype = restype
                _LIB = lib
    return _LIB


def _bytes_ptr(buf: Union[bytes, bytearray, memoryview]) -> Tuple[int, int, object]:
    if isinstance(buf, bytes):
        if not buf:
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


def _pack_strings(items: Collection[str]) -> Tuple[int, int, object, ctypes.Array[ctypes.c_uint64], int]:
    if not items:
        return 0, 0, b"", _EMPTY_U64, 0
    parts = [s.encode("utf-8") for s in items]
    offsets = (ctypes.c_uint64 * (len(parts) + 1))()
    pos = 0
    for i, part in enumerate(parts):
        pos += len(part)
        offsets[i + 1] = pos
    joined = b"".join(parts)
    ptr, length, keep = _bytes_ptr(joined)
    return ptr, length, keep, offsets, len(parts) + 1


def _pack_policy(
    allowed_special: Union[Literal["all"], Collection[str]],
    disallowed_special: Union[Literal["all"], Collection[str]],
) -> Tuple[int, Tuple[int, int, object, ctypes.Array[ctypes.c_uint64], int], int, Tuple[int, int, object, ctypes.Array[ctypes.c_uint64], int]]:
    if isinstance(allowed_special, str) and allowed_special != "all":
        raise ValueError(f"allowed_special must be 'all' or a collection of strings, got {allowed_special!r}")
    if isinstance(disallowed_special, str) and disallowed_special != "all":
        raise ValueError(f"disallowed_special must be 'all' or a collection of strings, got {disallowed_special!r}")
    allow_mode = 1 if allowed_special == "all" else 0
    allowed = _pack_strings(() if allow_mode else allowed_special)
    if disallowed_special == "all":
        dis_mode, disallowed = 1, _pack_strings(())
    elif not disallowed_special:
        dis_mode, disallowed = 0, _pack_strings(())
    else:
        dis_mode, disallowed = 2, _pack_strings(disallowed_special)
    return allow_mode, allowed, dis_mode, disallowed


def _check_num_threads(num_threads: int) -> int:
    n = int(num_threads)
    if n <= 0:
        raise ValueError(f"num_threads must be positive, got {num_threads}")
    return min(n, 0xFFFF_FFFF_FFFF_FFFF)


def _extend_u32(dst: array.array[int], src: Iterable[int]) -> None:
    try:
        dst.extend(iter(src) if isinstance(src, array.array) and src.typecode != _U32_TYPECODE else src)
    except OverflowError as exc:
        raise ValueError("Token ID out of uint32 range") from exc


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


def _read_special_tokens(vocab_handle: int) -> Dict[str, int]:
    lib = _lib()
    count = int(lib.bloodtok_vocab_added_count(vocab_handle))
    if count < 0:
        raise RuntimeError("bloodtok_vocab_added_count: invalid bloodtok vocab handle")
    specials: Dict[str, int] = {}
    cap = 128
    buf = (ctypes.c_uint8 * cap)()
    out_len = (ctypes.c_uint64 * 1)()
    out_id = (ctypes.c_uint32 * 1)()
    out_special = (ctypes.c_uint32 * 1)()
    for idx in range(count):
        st = lib.bloodtok_vocab_added_token(vocab_handle, idx, buf, cap, out_len, 1, out_id, 1, out_special, 1)
        if st == _STATUS_BUFFER_TOO_SMALL:
            cap = max(int(out_len[0]), cap * 2)
            buf = (ctypes.c_uint8 * cap)()
            st = lib.bloodtok_vocab_added_token(vocab_handle, idx, buf, cap, out_len, 1, out_id, 1, out_special, 1)
        _check_status(st, "bloodtok_vocab_added_token")
        if out_special[0]:
            specials[bytes(memoryview(buf)[: int(out_len[0])]).decode("utf-8")] = int(out_id[0])
    return specials


class _PooledEncoder:
    __slots__ = ("handle", "cache_gen", "tok_cap", "tok_buf", "byte_cap", "byte_buf", "out_len")

    def __init__(self, vocab_handle: int, cache_gen: int):
        out_handle = (ctypes.c_uint64 * 1)()
        _check_status(_lib().bloodtok_encoder_new(vocab_handle, out_handle, 1), "bloodtok_encoder_new")
        self.handle = int(out_handle[0])
        self.cache_gen = cache_gen
        self.tok_cap = 4096
        self.tok_buf = (ctypes.c_uint32 * self.tok_cap)()
        self.byte_cap = 16384
        self.byte_buf = (ctypes.c_uint8 * self.byte_cap)()
        self.out_len = (ctypes.c_uint64 * 1)()

    def close(self) -> None:
        h = self.handle
        if h:
            self.handle = 0
            _lib().bloodtok_encoder_free(h)

    def __del__(self) -> None:
        if getattr(self, "handle", 0):
            try:
                self.close()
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

    def read_last_bytes(self, needed: int) -> bytes:
        self.ensure_byte_buf(needed)
        st = _lib().bloodtok_encoder_copy_last_bytes(self.handle, self.byte_buf, self.byte_cap, self.out_len, 1)
        _check_status(st, "bloodtok_encoder_copy_last_bytes")
        return bytes(memoryview(self.byte_buf)[: int(self.out_len[0])])

    def raise_disallowed(self) -> None:
        token = self.read_last_bytes(int(self.out_len[0])).decode("utf-8", errors="replace")
        raise ValueError(
            f"Encountered text corresponding to disallowed special token {token!r}.\n"
            "If you want this text to be encoded as a special token, pass it to `allowed_special`, "
            "e.g. `allowed_special={...}` or `allowed_special='all'`.\n"
            "If you want this text to be encoded as normal text, disable the check by passing "
            "`disallowed_special=()`."
        )


class Encoding:
    """Thread-safe, drop-in tiktoken-compatible Encoding backed by Blood's `libbloodtok`."""

    def __init__(self, name: str, vocab_handle: int):
        if vocab_handle == 0:
            raise ValueError(f"Failed to load vocabulary for {name!r}")
        self.name = name
        self._vocab_handle = vocab_handle
        self._pool: List[_PooledEncoder] = []
        self._cache_gen = 0
        self._lock = threading.Lock()
        self._n_vocab = int(_lib().bloodtok_vocab_n_vocab(vocab_handle))
        if self._n_vocab < 0:
            raise RuntimeError("Invalid bloodtok vocabulary handle")
        self._special_tokens = _read_special_tokens(vocab_handle)
        self._eot_token = self._special_tokens.get("<|endoftext|>")

    def close(self) -> None:
        with self._lock:
            vocab = self._vocab_handle
            self._vocab_handle = 0
            pooled = self._pool
            self._pool = []
        for enc in pooled:
            enc.close()
        if vocab:
            _lib().bloodtok_vocab_free(vocab)

    def __enter__(self) -> "Encoding":
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def __del__(self) -> None:
        if getattr(self, "_vocab_handle", 0) or getattr(self, "_pool", None):
            try:
                self.close()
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
        with self._lock:
            if self._vocab_handle == 0:
                raise RuntimeError("Encoding has been closed")
            self._cache_gen += 1
            gen = self._cache_gen
            pooled = self._pool
            self._pool = []
        try:
            for enc in pooled:
                _check_status(_lib().bloodtok_encoder_clear_cache(enc.handle), "bloodtok_encoder_clear_cache")
                enc.cache_gen = gen
        finally:
            for enc in pooled:
                self._release(enc)

    def _acquire(self) -> _PooledEncoder:
        with self._lock:
            if self._vocab_handle == 0:
                raise RuntimeError("Encoding has been closed")
            gen = self._cache_gen
            enc = self._pool.pop() if self._pool else _PooledEncoder(self._vocab_handle, gen)
        try:
            if enc.cache_gen != gen:
                _check_status(_lib().bloodtok_encoder_clear_cache(enc.handle), "bloodtok_encoder_clear_cache")
                enc.cache_gen = gen
        except Exception:
            self._release(enc)
            raise
        return enc

    def _release(self, enc: _PooledEncoder) -> None:
        with self._lock:
            if self._vocab_handle != 0:
                self._pool.append(enc)
                return
        enc.close()

    def _encode_raw(
        self,
        enc: _PooledEncoder,
        raw: Union[bytes, bytearray, memoryview],
        allowed_special: Union[Literal["all"], Collection[str]] = frozenset(),
        disallowed_special: Union[Literal["all"], Collection[str]] = (),
    ) -> int:
        ptr, length, _keep = _bytes_ptr(raw)
        a_mode, (a_ptr, a_len, _ak, a_off, a_off_n), d_mode, (d_ptr, d_len, _dk, d_off, d_off_n) = _pack_policy(
            allowed_special, disallowed_special
        )
        lib = _lib()
        st = lib.bloodtok_encoder_encode(
            enc.handle, ptr, length, a_mode, a_ptr, a_len, a_off, a_off_n,
            d_mode, d_ptr, d_len, d_off, d_off_n, enc.tok_buf, enc.tok_cap, enc.out_len, 1,
        )
        if st == _STATUS_DISALLOWED_SPECIAL:
            enc.raise_disallowed()
        if st == _STATUS_BUFFER_TOO_SMALL:
            enc.ensure_tok_buf(int(enc.out_len[0]))
            st = lib.bloodtok_encoder_copy_last_tokens(enc.handle, enc.tok_buf, enc.tok_cap, enc.out_len, 1)
        _check_status(st, "bloodtok_encoder_encode")
        return int(enc.out_len[0])

    def encode_ordinary(self, text: str) -> List[int]:
        return self.encode_ordinary_bytes(text.encode("utf-8"))

    def encode_ordinary_bytes(self, raw: Union[bytes, bytearray, memoryview]) -> List[int]:
        enc = self._acquire()
        try:
            n = self._encode_raw(enc, raw)
            return enc.tok_buf[:n]
        finally:
            self._release(enc)

    def encode_ordinary_array(self, raw: Union[bytes, bytearray, memoryview]) -> array.array[int]:
        enc = self._acquire()
        try:
            n = self._encode_raw(enc, raw)
            out = array.array(_U32_TYPECODE)
            out.frombytes(memoryview(enc.tok_buf).cast("B")[: n * 4])
            return out
        finally:
            self._release(enc)

    def count(
        self,
        text: str,
        *,
        allowed_special: Union[Literal["all"], Collection[str]] = frozenset(),
        disallowed_special: Union[Literal["all"], Collection[str]] = "all",
    ) -> int:
        return self._count_raw(text.encode("utf-8"), allowed_special, disallowed_special)

    def count_ordinary(self, text: str) -> int:
        return self.count_ordinary_bytes(text.encode("utf-8"))

    def count_ordinary_bytes(self, raw: Union[bytes, bytearray, memoryview]) -> int:
        return self._count_raw(raw, frozenset(), ())

    def _count_raw(
        self,
        raw: Union[bytes, bytearray, memoryview],
        allowed_special: Union[Literal["all"], Collection[str]],
        disallowed_special: Union[Literal["all"], Collection[str]],
    ) -> int:
        enc = self._acquire()
        try:
            ptr, length, _keep = _bytes_ptr(raw)
            a_mode, (a_ptr, a_len, _ak, a_off, a_off_n), d_mode, (d_ptr, d_len, _dk, d_off, d_off_n) = _pack_policy(
                allowed_special, disallowed_special
            )
            st = _lib().bloodtok_encoder_count(
                enc.handle, ptr, length, a_mode, a_ptr, a_len, a_off, a_off_n,
                d_mode, d_ptr, d_len, d_off, d_off_n, enc.out_len, 1,
            )
            if st == _STATUS_DISALLOWED_SPECIAL:
                enc.raise_disallowed()
            _check_status(st, "bloodtok_encoder_count")
            return int(enc.out_len[0])
        finally:
            self._release(enc)

    def encode(
        self,
        text: str,
        *,
        allowed_special: Union[Literal["all"], Collection[str]] = frozenset(),
        disallowed_special: Union[Literal["all"], Collection[str]] = "all",
    ) -> List[int]:
        enc = self._acquire()
        try:
            n = self._encode_raw(enc, text.encode("utf-8"), allowed_special, disallowed_special)
            return enc.tok_buf[:n]
        finally:
            self._release(enc)

    def encode_ordinary_batch(self, texts: Sequence[str], *, num_threads: int = 8) -> List[List[int]]:
        return self.encode_batch(texts, num_threads=num_threads, allowed_special=frozenset(), disallowed_special=())

    def _ensure_open(self) -> None:
        with self._lock:
            if self._vocab_handle == 0:
                raise RuntimeError("Encoding has been closed")

    def encode_batch(
        self,
        texts: Sequence[str],
        *,
        num_threads: int = 8,
        allowed_special: Union[Literal["all"], Collection[str]] = frozenset(),
        disallowed_special: Union[Literal["all"], Collection[str]] = "all",
    ) -> List[List[int]]:
        workers = _check_num_threads(num_threads)
        a_mode, (a_ptr, a_len, _ak, a_off, a_off_n), d_mode, (d_ptr, d_len, _dk, d_off, d_off_n) = _pack_policy(
            allowed_special, disallowed_special
        )
        n = len(texts)
        if n == 0:
            self._ensure_open()
            return []
        enc = self._acquire()
        try:
            ptr, length, _keep, in_off, in_off_n = _pack_strings(texts)
            out_off = (ctypes.c_uint64 * in_off_n)()
            lib = _lib()
            st = lib.bloodtok_encoder_encode_batch(
                enc.handle, ptr, length, in_off, in_off_n,
                a_mode, a_ptr, a_len, a_off, a_off_n,
                d_mode, d_ptr, d_len, d_off, d_off_n,
                workers, enc.tok_buf, enc.tok_cap, enc.out_len, 1, out_off, in_off_n,
            )
            if st == _STATUS_DISALLOWED_SPECIAL:
                enc.raise_disallowed()
            if st == _STATUS_BUFFER_TOO_SMALL:
                enc.ensure_tok_buf(int(enc.out_len[0]))
                st = lib.bloodtok_encoder_copy_last_tokens(enc.handle, enc.tok_buf, enc.tok_cap, enc.out_len, 1)
            _check_status(st, "bloodtok_encoder_encode_batch")
            offs = out_off[:in_off_n]
            buf = enc.tok_buf
            return [buf[offs[i] : offs[i + 1]] for i in range(n)]
        finally:
            self._release(enc)

    def decode_bytes(self, tokens: Iterable[int]) -> bytes:
        enc = self._acquire()
        try:
            if isinstance(tokens, array.array) and tokens.typecode == _U32_TYPECODE:
                toks = tokens
            else:
                toks = array.array(_U32_TYPECODE)
                _extend_u32(toks, tokens)
            if not toks:
                return b""
            arr = (ctypes.c_uint32 * len(toks)).from_buffer(toks)
            lib = _lib()
            st = lib.bloodtok_encoder_decode(enc.handle, arr, len(toks), enc.byte_buf, enc.byte_cap, enc.out_len, 1)
            if st == _STATUS_BUFFER_TOO_SMALL:
                return enc.read_last_bytes(int(enc.out_len[0]))
            if st == _STATUS_UNKNOWN_TOKEN:
                raise KeyError(f"Invalid token for decoding: {enc.out_len[0]}")
            _check_status(st, "bloodtok_encoder_decode")
            return bytes(memoryview(enc.byte_buf)[: int(enc.out_len[0])])
        finally:
            self._release(enc)

    def decode(self, tokens: Iterable[int], errors: str = "replace") -> str:
        return self.decode_bytes(tokens).decode("utf-8", errors=errors)

    def decode_batch(
        self, batch: Sequence[Iterable[int]], *, errors: str = "replace", num_threads: int = 8
    ) -> List[str]:
        workers = _check_num_threads(num_threads)
        n = len(batch)
        if n == 0:
            self._ensure_open()
            return []
        enc = self._acquire()
        try:
            in_off = (ctypes.c_uint64 * (n + 1))()
            flat = array.array(_U32_TYPECODE)
            for i, row in enumerate(batch):
                _extend_u32(flat, row)
                in_off[i + 1] = len(flat)
            tok_arr = (ctypes.c_uint32 * len(flat)).from_buffer(flat) if flat else None
            out_off = (ctypes.c_uint64 * (n + 1))()
            lib = _lib()
            st = lib.bloodtok_encoder_decode_batch(
                enc.handle, tok_arr, len(flat), in_off, n + 1,
                workers, enc.byte_buf, enc.byte_cap, enc.out_len, 1, out_off, n + 1,
            )
            if st == _STATUS_UNKNOWN_TOKEN:
                raise KeyError(f"Invalid token for decoding: {enc.out_len[0]}")
            if st == _STATUS_BUFFER_TOO_SMALL:
                enc.ensure_byte_buf(int(enc.out_len[0]))
                st = lib.bloodtok_encoder_copy_last_bytes(enc.handle, enc.byte_buf, enc.byte_cap, enc.out_len, 1)
            _check_status(st, "bloodtok_encoder_decode_batch")
            offs = out_off[: n + 1]
            mv = memoryview(enc.byte_buf)
            return [bytes(mv[offs[i] : offs[i + 1]]).decode("utf-8", errors=errors) for i in range(n)]
        finally:
            self._release(enc)


def _load_vocab_file(path: Union[str, os.PathLike[str]], name: str, *, fmt: int) -> int:
    path_bytes = os.fsencode(path)
    enc_bytes = b"" if fmt == 1 else name.encode("utf-8")
    p_ptr, p_len, _pk = _bytes_ptr(path_bytes)
    e_ptr, e_len, _ek = _bytes_ptr(enc_bytes)
    out_handle = (ctypes.c_uint64 * 1)()
    st = _lib().bloodtok_vocab_load_file(p_ptr, p_len, e_ptr, e_len, fmt, out_handle, 1)
    if st == _STATUS_IO_ERROR:
        if not os.path.exists(path):
            raise FileNotFoundError(os.fspath(path))
        raise OSError(f"Failed to read vocabulary file {os.fspath(path)!r}")
    if st != _STATUS_OK:
        raise ValueError(f"Failed to load vocabulary for {name!r}: {_LOAD_ERRORS.get(st, f'FFI status {st}')}")
    return int(out_handle[0])


def _official_encoding_info(name: str) -> Tuple[str, str]:
    n_ptr, n_len, _nk = _bytes_ptr(name.encode("utf-8"))
    url_cap, file_cap = 256, 128
    url_buf, file_buf = (ctypes.c_uint8 * url_cap)(), (ctypes.c_uint8 * file_cap)()
    url_len, file_len = (ctypes.c_uint64 * 1)(), (ctypes.c_uint64 * 1)()
    lib = _lib()
    st = lib.bloodtok_official_encoding_info(
        n_ptr, n_len, url_buf, url_cap, url_len, 1, file_buf, file_cap, file_len, 1
    )
    if st == _STATUS_BUFFER_TOO_SMALL:
        url_cap, file_cap = max(url_cap, int(url_len[0])), max(file_cap, int(file_len[0]))
        url_buf, file_buf = (ctypes.c_uint8 * url_cap)(), (ctypes.c_uint8 * file_cap)()
        st = lib.bloodtok_official_encoding_info(
            n_ptr, n_len, url_buf, url_cap, url_len, 1, file_buf, file_cap, file_len, 1
        )
    if st == _STATUS_UNKNOWN_ENCODING:
        raise ValueError(f"Unknown OpenAI encoding {name!r}")
    _check_status(st, "bloodtok_official_encoding_info")
    return (
        bytes(memoryview(url_buf)[: int(url_len[0])]).decode("utf-8"),
        bytes(memoryview(file_buf)[: int(file_len[0])]).decode("utf-8"),
    )


def from_tiktoken_file(path: Union[str, os.PathLike[str]], name: str = "cl100k_base") -> Encoding:
    return Encoding(name, _load_vocab_file(path, name, fmt=0))


def from_hf_json(path: Union[str, os.PathLike[str]], name: Optional[str] = None) -> Encoding:
    label = name or os.path.basename(os.fspath(path))
    return Encoding(label, _load_vocab_file(path, label, fmt=1))


def get_encoding(name: str, cache_dir: Optional[str] = None) -> Encoding:
    url, vocab_file = _official_encoding_info(name)
    cdir = cache_dir or os.environ.get("BLOODTOK_CACHE_DIR") or os.path.join(os.path.expanduser("~"), ".cache", "bloodtok")
    cached = os.path.join(cdir, vocab_file)
    if os.path.exists(cached):
        return Encoding(name, _load_vocab_file(cached, name, fmt=2))
    os.makedirs(cdir, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=cdir, prefix=".tmp_vocab_")
    handle = 0
    try:
        with os.fdopen(fd, "wb") as out_f, urllib.request.urlopen(url, timeout=60) as resp:
            while chunk := resp.read(65536):
                out_f.write(chunk)
        handle = _load_vocab_file(tmp_path, name, fmt=2)
        os.replace(tmp_path, cached)
        vocab_handle, handle = handle, 0
        return Encoding(name, vocab_handle)
    except Exception:
        if handle:
            try:
                _lib().bloodtok_vocab_free(handle)
            except Exception:
                pass
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def encoding_for_model(model_name: str, cache_dir: Optional[str] = None) -> Encoding:
    m_ptr, m_len, _mk = _bytes_ptr(model_name.encode("utf-8"))
    cap = 64
    buf = (ctypes.c_uint8 * cap)()
    out_len = (ctypes.c_uint64 * 1)()
    lib = _lib()
    st = lib.bloodtok_encoding_for_model(m_ptr, m_len, buf, cap, out_len, 1)
    if st == _STATUS_BUFFER_TOO_SMALL:
        cap = max(cap, int(out_len[0]))
        buf = (ctypes.c_uint8 * cap)()
        st = lib.bloodtok_encoding_for_model(m_ptr, m_len, buf, cap, out_len, 1)
    if st == _STATUS_UNKNOWN_ENCODING:
        raise KeyError(
            f"Could not automatically map {model_name!r} to an encoding. "
            "Use get_encoding() or from_hf_json()."
        )
    _check_status(st, "bloodtok_encoding_for_model")
    enc_name = bytes(memoryview(buf)[: int(out_len[0])]).decode("utf-8")
    return get_encoding(enc_name, cache_dir=cache_dir)
