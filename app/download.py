"""Model download for the Kubernetes Job `model-download` (HW2).

Downloads MODEL_URL to MODEL_PATH (on the PVC) and checks MODEL_SHA256.
If the file is already there with the right checksum, nothing is downloaded,
so a re-run of the Job is cheap. If the network is unavailable and
FALLBACK_PATH exists (the copy baked into the image), that copy is used.

    python -m app.download
"""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
import tempfile
import urllib.request

from .model import sha256_of

DEFAULT_URL = (
    "https://huggingface.co/Ritual-Net/iris-classification/resolve/"
    "273d867c65e8e5fa5c64c23dcf19738282452beb/iris.onnx"
)
DEFAULT_SHA256 = "2fd989c146a9ae157f3c7844378c9c0250ba395a0e50890bf6d6b26638a7136e"


def log(msg: str) -> None:
    print(f"[model-download] {msg}", flush=True)


def download(url: str, dest: str, expected_sha: str, timeout: float = 60) -> None:
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(dest) or ".", prefix=".download-")
    try:
        h = hashlib.sha256()
        with os.fdopen(fd, "wb") as out, urllib.request.urlopen(url, timeout=timeout) as resp:
            for chunk in iter(lambda: resp.read(1 << 16), b""):
                h.update(chunk)
                out.write(chunk)
        got = h.hexdigest()
        if expected_sha and got != expected_sha:
            raise ValueError(f"checksum mismatch: expected {expected_sha}, got {got}")
        os.chmod(tmp, 0o644)
        os.replace(tmp, dest)  # atomic: readers never see a half-written file
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def main() -> int:
    url = os.getenv("MODEL_URL", DEFAULT_URL)
    dest = os.getenv("MODEL_PATH", "/mnt/models/iris.onnx")
    expected = os.getenv("MODEL_SHA256", DEFAULT_SHA256)
    fallback = os.getenv("FALLBACK_PATH", "/app/model/iris.onnx")

    if os.path.exists(dest) and (not expected or sha256_of(dest) == expected):
        log(f"{dest} already present with the expected checksum, skipping download")
        return 0

    try:
        log(f"downloading {url} -> {dest}")
        download(url, dest, expected)
    except Exception as exc:
        log(f"download failed: {exc}")
        if fallback and os.path.exists(fallback) and (not expected or sha256_of(fallback) == expected):
            log(f"copying the model baked into the image from {fallback}")
            tmp = dest + ".tmp"
            shutil.copyfile(fallback, tmp)
            os.chmod(tmp, 0o644)
            os.replace(tmp, dest)
        else:
            return 1

    log(f"done: {dest} sha256={sha256_of(dest)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
