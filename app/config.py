"""Service settings, read once from environment variables.

MODEL_NAME and MODEL_PATH can be overridden at run time.
MODEL_VERSION is baked into the image at build time (from the git tag in CI).
"""

from __future__ import annotations

import os
from dataclasses import dataclass


def _int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return int(raw)


def _float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return float(raw)


@dataclass(frozen=True)
class Settings:
    model_name: str
    model_path: str
    model_version: str
    server_name: str
    server_version: str
    max_batch: int
    max_body_bytes: int
    model_wait_seconds: float

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            model_name=os.getenv("MODEL_NAME", "iris"),
            model_path=os.getenv("MODEL_PATH", "/app/model/iris.onnx"),
            model_version=os.getenv("MODEL_VERSION", "1"),
            server_name=os.getenv("SERVER_NAME", "iris-oip-server"),
            server_version=os.getenv("SERVER_VERSION", os.getenv("MODEL_VERSION", "1")),
            max_batch=_int("MAX_BATCH", 256),
            max_body_bytes=_int("MAX_BODY_BYTES", 1_000_000),
            # How long the background loader keeps retrying while the model file
            # is missing or broken.
            # 0 means retry forever; readiness stays 503 until the model loads.
            model_wait_seconds=_float("MODEL_WAIT_SECONDS", 0),
        )
