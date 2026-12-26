#!/usr/bin/env python3
"""Build a self-contained PEP 427 platform wheel bundling libpulse.so / libpulse.dylib."""

import argparse
import base64
import hashlib
import os
from pathlib import Path
import tomllib
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def read_pyproject_meta() -> dict[str, str]:
    return tomllib.loads((ROOT / "python" / "pyproject.toml").read_text(encoding="utf-8"))["project"]


def sha256_b64(data: bytes) -> str:
    digest = hashlib.sha256(data).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", required=True, help="Path to libpulse.so or libpulse.dylib")
    ap.add_argument("--version", default=None, help="Package version (defaults to python/pyproject.toml)")
    ap.add_argument("--plat", required=True, help="Wheel platform tag, e.g. manylinux_2_34_x86_64")
    ap.add_argument("--out", default="dist", help="Output directory")
    args = ap.parse_args()

    meta = read_pyproject_meta()
    ver = (args.version or meta["version"]).lstrip("v")
    os.makedirs(args.out, exist_ok=True)
    lib_name = os.path.basename(args.lib)
    dist_info = f"pulse_tok-{ver}.dist-info"
    whl_name = f"pulse_tok-{ver}-py3-none-{args.plat}.whl"
    whl_path = os.path.join(args.out, whl_name)

    readme = (ROOT / "README.md").read_bytes()
    license_txt = (ROOT / "LICENSE").read_bytes()
    init_py = (ROOT / "python" / "pulse_tok" / "__init__.py").read_bytes()
    py_typed = (ROOT / "python" / "pulse_tok" / "py.typed").read_bytes()
    lib_bytes = Path(args.lib).read_bytes()

    metadata = (
        f"Metadata-Version: 2.1\n"
        f"Name: {meta['name']}\n"
        f"Version: {ver}\n"
        f"Summary: {meta['description']}\n"
        f"License: {meta['license']}\n"
        f"Requires-Python: {meta['requires-python']}\n"
        f"Description-Content-Type: text/markdown\n\n"
    ).encode("utf-8") + readme

    wheel_meta = (
        f"Wheel-Version: 1.0\n"
        f"Generator: pulse-build-wheel\n"
        f"Root-Is-Purelib: false\n"
        f"Tag: py3-none-{args.plat}\n"
    ).encode("utf-8")

    entries = [
        ("pulse_tok/__init__.py", init_py, 0o644),
        ("pulse_tok/py.typed", py_typed, 0o644),
        (f"pulse_tok/{lib_name}", lib_bytes, 0o755),
        (f"{dist_info}/METADATA", metadata, 0o644),
        (f"{dist_info}/WHEEL", wheel_meta, 0o644),
        (f"{dist_info}/LICENSE", license_txt, 0o644),
    ]

    records = []
    with zipfile.ZipFile(whl_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for arcname, data, mode in entries:
            zi = zipfile.ZipInfo(arcname)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = (mode & 0xFFFF) << 16
            zf.writestr(zi, data)
            records.append(f"{arcname},sha256={sha256_b64(data)},{len(data)}")
        rec_name = f"{dist_info}/RECORD"
        records.append(f"{rec_name},,")
        zi_rec = zipfile.ZipInfo(rec_name)
        zi_rec.compress_type = zipfile.ZIP_DEFLATED
        zi_rec.external_attr = (0o644 & 0xFFFF) << 16
        zf.writestr(zi_rec, ("\n".join(records) + "\n").encode("utf-8"))

    print(f"Built {whl_path} ({os.path.getsize(whl_path):,} bytes)")


if __name__ == "__main__":
    main()
