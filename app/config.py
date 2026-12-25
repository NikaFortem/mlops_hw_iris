"""Service settings, read once from environment variables.

MODEL_NAME and MODEL_PATH come from the ConfigMap in Kubernetes (HW2).
MODEL_VERSION is baked into the image at build time, so two images differ
in their metadata (HW2 update/rollback task).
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
    # Optional feature store (Redis) for HW2 extra task.
    redis_host: str
    redis_port: int
    redis_db: int
    redis_username: str
    redis_password: str
    redis_password_file: str
    redis_timeout: float
    feature_key_prefix: str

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
            # is missing or broken (e.g. the download Job is still running).
            # 0 means retry forever; readiness stays 503 until the model loads.
            model_wait_seconds=_float("MODEL_WAIT_SECONDS", 0),
            redis_host=os.getenv("REDIS_HOST", ""),
            redis_port=_int("REDIS_PORT", 6379),
            redis_db=_int("REDIS_DB", 0),
            redis_username=os.getenv("REDIS_USERNAME", ""),
            redis_password=os.getenv("REDIS_PASSWORD", ""),
            # A mounted Secret file is re-read on every connection, so rotated
            # credentials are picked up without restarting the pod.
            redis_password_file=os.getenv("REDIS_PASSWORD_FILE", ""),
            redis_timeout=_float("REDIS_TIMEOUT", 2.0),
            feature_key_prefix=os.getenv("FEATURE_KEY_PREFIX", ""),
        )
