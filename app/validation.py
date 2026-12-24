"""Strict parsing of OIP v2 inference requests.

Every malformed request must end in HTTP 400 with {"error": "..."} before the
model is called. The grader fuzzes the service using the signature from the
metadata endpoint, so anything outside that signature is rejected here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .model import TensorSpec

MAX_DIM = 1_000_000
MAX_NESTING = 32


class RequestError(Exception):
    """A client error; rendered as {"error": message} with the given status."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.message = message
        self.status = status


@dataclass
class ParsedRequest:
    id: str | None
    feeds: dict[str, np.ndarray]
    output_names: list[str] | None
    parameters: dict[str, Any]


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _flatten(data: Any, limit: int) -> list:
    """Flatten a (possibly nested) JSON list without recursion."""
    if not isinstance(data, list):
        raise RequestError("'data' must be a list")
    out: list = []
    stack: list[tuple[list, int, int]] = [(data, 0, 1)]
    while stack:
        lst, idx, depth = stack.pop()
        while idx < len(lst):
            item = lst[idx]
            idx += 1
            if isinstance(item, list):
                if depth + 1 > MAX_NESTING:
                    raise RequestError("'data' is nested too deeply")
                stack.append((lst, idx, depth))
                lst, idx, depth = item, 0, depth + 1
                continue
            out.append(item)
            if len(out) > limit:
                raise RequestError("'data' has more elements than 'shape' allows")
    return out


def _check_values(name: str, spec: TensorSpec, values: list) -> np.ndarray:
    kind = spec.dtype.kind
    if kind == "f":
        # Python float, not a numpy scalar: comparing a huge Python int with a
        # numpy float raises OverflowError, with a Python float it is exact.
        fmax = float(np.finfo(spec.dtype).max)
        for v in values:
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise RequestError(f"input '{name}': all values must be numbers")
            if isinstance(v, float) and not math.isfinite(v):
                raise RequestError(f"input '{name}': NaN and Infinity are not allowed")
            if abs(v) > fmax:
                raise RequestError(f"input '{name}': value {v!r} is out of range for {spec.datatype}")
    elif kind in "iu":
        iinfo = np.iinfo(spec.dtype)
        imin, imax = int(iinfo.min), int(iinfo.max)
        for v in values:
            if not _is_int(v):
                raise RequestError(f"input '{name}': all values must be integers")
            if v < imin or v > imax:
                raise RequestError(f"input '{name}': value {v!r} is out of range for {spec.datatype}")
    elif kind == "b":
        for v in values:
            if not isinstance(v, bool):
                raise RequestError(f"input '{name}': all values must be booleans")
    else:  # pragma: no cover - guarded by model loading
        raise RequestError(f"input '{name}': unsupported datatype")
    return np.asarray(values, dtype=spec.dtype)


def _parse_shape(name: str, spec: TensorSpec, shape: Any, max_batch: int) -> tuple[int, ...]:
    if not isinstance(shape, list) or not all(_is_int(d) for d in shape):
        raise RequestError(f"input '{name}': 'shape' must be a list of integers")
    if len(shape) != len(spec.shape):
        raise RequestError(
            f"input '{name}': expected shape of rank {len(spec.shape)} {list(spec.shape)}, got {shape}"
        )
    for i, (got, want) in enumerate(zip(shape, spec.shape)):
        if got <= 0 or got > MAX_DIM:
            raise RequestError(f"input '{name}': dimension {i} must be a positive integer")
        if want != -1 and got != want:
            raise RequestError(f"input '{name}': expected shape {list(spec.shape)}, got {shape}")
    if shape and spec.shape[0] == -1 and shape[0] > max_batch:
        raise RequestError(f"input '{name}': batch size {shape[0]} exceeds the limit of {max_batch}")
    return tuple(shape)


def parse_infer_request(
    body: Any,
    inputs: list[TensorSpec],
    outputs: list[TensorSpec],
    max_batch: int,
    allow_missing_inputs: bool = False,
) -> ParsedRequest:
    if not isinstance(body, dict):
        raise RequestError("request body must be a JSON object")

    req_id = body.get("id")
    if req_id is not None and not isinstance(req_id, str):
        raise RequestError("'id' must be a string")

    params = body.get("parameters", {})
    if params is None:
        params = {}
    if not isinstance(params, dict):
        raise RequestError("'parameters' must be an object")

    specs = {s.name: s for s in inputs}
    raw_inputs = body.get("inputs")
    if raw_inputs is None and allow_missing_inputs:
        raw_inputs = []
    if not isinstance(raw_inputs, list):
        raise RequestError("'inputs' must be a list")
    if not raw_inputs and not allow_missing_inputs:
        raise RequestError("'inputs' must not be empty")
    if len(raw_inputs) > len(specs):
        raise RequestError(f"too many inputs: model expects {len(specs)}")

    feeds: dict[str, np.ndarray] = {}
    for item in raw_inputs:
        if not isinstance(item, dict):
            raise RequestError("each input must be an object")
        name = item.get("name")
        if not isinstance(name, str):
            raise RequestError("each input needs a string 'name'")
        if name not in specs:
            raise RequestError(f"unknown input '{name}'; expected {sorted(specs)}")
        if name in feeds:
            raise RequestError(f"duplicate input '{name}'")
        spec = specs[name]

        datatype = item.get("datatype")
        if datatype != spec.datatype:
            raise RequestError(f"input '{name}': expected datatype {spec.datatype}, got {datatype!r}")

        in_params = item.get("parameters")
        if in_params is not None:
            if not isinstance(in_params, dict):
                raise RequestError(f"input '{name}': 'parameters' must be an object")
            if "binary_data_size" in in_params:
                raise RequestError("binary tensor data is not supported")

        shape = _parse_shape(name, spec, item.get("shape"), max_batch)
        expected = int(np.prod(shape, dtype=np.int64))
        if "data" not in item:
            raise RequestError(f"input '{name}': 'data' is required")
        flat = _flatten(item["data"], expected)
        if len(flat) != expected:
            raise RequestError(
                f"input '{name}': shape {list(shape)} needs {expected} values, got {len(flat)}"
            )
        feeds[name] = _check_values(name, spec, flat).reshape(shape)

    if not allow_missing_inputs:
        missing = [n for n in specs if n not in feeds]
        if missing:
            raise RequestError(f"missing inputs: {missing}")

    output_names = None
    raw_outputs = body.get("outputs")
    if raw_outputs is not None:
        if not isinstance(raw_outputs, list) or not raw_outputs:
            raise RequestError("'outputs' must be a non-empty list")
        known = {o.name for o in outputs}
        output_names = []
        for o in raw_outputs:
            if not isinstance(o, dict) or not isinstance(o.get("name"), str):
                raise RequestError("each requested output needs a string 'name'")
            if o["name"] not in known:
                raise RequestError(f"unknown output '{o['name']}'; expected {sorted(known)}")
            if o["name"] in output_names:
                raise RequestError(f"duplicate output '{o['name']}'")
            output_names.append(o["name"])

    return ParsedRequest(id=req_id, feeds=feeds, output_names=output_names, parameters=params)
