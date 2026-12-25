"""Tiny Redis client for the optional feature store (HW2 extra task).

A Redis client library is not in the allowed dependency list, so this speaks
the RESP protocol over a plain socket. Only AUTH, SELECT and GET are needed.

Contract: the key holds a JSON list of feature values for one object, e.g.
    SET flower:1 "[1.038, 0.559, 1.104, 1.712]"
A request with  "parameters": {"feature_key": "flower:1"}  is answered with
those features instead of the values in "inputs". If the key is not in Redis,
the request's own "inputs" are used (or 404 if it has none).
"""

from __future__ import annotations

import json
import math
import socket
from typing import Any


class FeatureStoreError(Exception):
    def __init__(self, message: str, status: int):
        super().__init__(message)
        self.message = message
        self.status = status


def _encode(*parts: str) -> bytes:
    out = [f"*{len(parts)}\r\n".encode()]
    for p in parts:
        b = p.encode()
        out.append(f"${len(b)}\r\n".encode() + b + b"\r\n")
    return b"".join(out)


class _Reader:
    def __init__(self, sock: socket.socket):
        self.f = sock.makefile("rb")

    def line(self) -> bytes:
        data = self.f.readline(1 << 16)
        if not data.endswith(b"\r\n"):
            raise FeatureStoreError("feature store: connection closed", 503)
        return data[:-2]

    def reply(self) -> Any:
        head = self.line()
        if not head:
            raise FeatureStoreError("feature store: empty reply", 503)
        kind, rest = head[:1], head[1:]
        if kind == b"+":
            return rest.decode()
        if kind == b"-":
            raise FeatureStoreError(f"feature store error: {rest.decode(errors='replace')}", 503)
        if kind == b":":
            return int(rest)
        if kind == b"$":
            n = int(rest)
            if n < 0:
                return None
            if n > 1 << 20:
                raise FeatureStoreError("feature store: value too large", 400)
            data = self.f.read(n + 2)
            return data[:-2]
        raise FeatureStoreError("feature store: unexpected reply", 503)


class RedisFeatureStore:
    def __init__(self, host: str, port: int, db: int, username: str, password: str,
                 timeout: float, key_prefix: str = "", password_file: str = ""):
        self.host, self.port, self.db = host, port, db
        self.username, self._password = username, password
        self.timeout, self.key_prefix = timeout, key_prefix
        self.password_file = password_file

    @property
    def password(self) -> str:
        """Password from the mounted Secret file if present, else from the env var."""
        if self.password_file:
            try:
                with open(self.password_file, encoding="utf-8") as f:
                    return f.read().strip()
            except OSError:
                pass
        return self._password

    def get(self, key: str) -> bytes | None:
        try:
            with socket.create_connection((self.host, self.port), timeout=self.timeout) as sock:
                reader = _Reader(sock)
                password = self.password
                if password:
                    args = ("AUTH", self.username, password) if self.username else ("AUTH", password)
                    sock.sendall(_encode(*args))
                    reader.reply()
                if self.db:
                    sock.sendall(_encode("SELECT", str(self.db)))
                    reader.reply()
                sock.sendall(_encode("GET", self.key_prefix + key))
                return reader.reply()
        except FeatureStoreError:
            raise
        except (OSError, ValueError) as exc:
            raise FeatureStoreError(f"feature store unavailable: {exc}", 503) from exc

    def features(self, key: str, n_features: int) -> list[float]:
        raw = self.get(key)
        if raw is None:
            raise FeatureStoreError(f"feature key '{key}' not found", 404)
        try:
            value = json.loads(raw)
        except (ValueError, UnicodeDecodeError):
            # also accept "1.0,2.0,3.0,4.0"
            try:
                value = [float(x) for x in raw.decode().split(",")]
            except (ValueError, UnicodeDecodeError):
                raise FeatureStoreError(f"feature key '{key}' holds an unreadable value", 422)
        if isinstance(value, dict) and "features" in value:
            value = value["features"]
        if (
            not isinstance(value, list)
            or len(value) != n_features
            or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in value)
        ):
            raise FeatureStoreError(
                f"feature key '{key}' must hold a JSON list of {n_features} numbers", 422
            )
        return [float(v) for v in value]
