"""Loading an ONNX model and running it without onnxruntime.

Only the `onnx` package is allowed in the image, so inference uses
`onnx.reference.ReferenceEvaluator` (a pure-Python executor). That is slow for
big networks but takes well under a millisecond for the tiny iris MLP.

The input/output signature published in /v2/models/{name} is read from the
ONNX graph itself, so the metadata always matches the file that is loaded.
"""

from __future__ import annotations

import hashlib
import threading
from dataclasses import dataclass

import numpy as np
import onnx
from onnx import TensorProto
from onnx.reference import ReferenceEvaluator

# ONNX element type -> (OIP datatype, numpy dtype)
_ONNX_TO_OIP: dict[int, tuple[str, np.dtype]] = {
    TensorProto.FLOAT: ("FP32", np.dtype(np.float32)),
    TensorProto.DOUBLE: ("FP64", np.dtype(np.float64)),
    TensorProto.FLOAT16: ("FP16", np.dtype(np.float16)),
    TensorProto.INT8: ("INT8", np.dtype(np.int8)),
    TensorProto.INT16: ("INT16", np.dtype(np.int16)),
    TensorProto.INT32: ("INT32", np.dtype(np.int32)),
    TensorProto.INT64: ("INT64", np.dtype(np.int64)),
    TensorProto.UINT8: ("UINT8", np.dtype(np.uint8)),
    TensorProto.UINT16: ("UINT16", np.dtype(np.uint16)),
    TensorProto.UINT32: ("UINT32", np.dtype(np.uint32)),
    TensorProto.UINT64: ("UINT64", np.dtype(np.uint64)),
    TensorProto.BOOL: ("BOOL", np.dtype(np.bool_)),
}

_NP_TO_OIP: dict[np.dtype, str] = {dt: name for name, dt in _ONNX_TO_OIP.values()}


@dataclass(frozen=True)
class TensorSpec:
    name: str
    datatype: str  # OIP datatype, e.g. "FP32"
    dtype: np.dtype
    shape: tuple[int, ...]  # -1 marks a dynamic dimension

    def to_metadata(self) -> dict:
        return {"name": self.name, "datatype": self.datatype, "shape": list(self.shape)}


class ModelLoadError(RuntimeError):
    pass


def _spec_from_value_info(vi: onnx.ValueInfoProto) -> TensorSpec:
    ttype = vi.type.tensor_type
    if not vi.type.HasField("tensor_type"):
        raise ModelLoadError(f"{vi.name}: only tensor inputs/outputs are supported")
    if ttype.elem_type not in _ONNX_TO_OIP:
        raise ModelLoadError(f"{vi.name}: unsupported element type {ttype.elem_type}")
    datatype, dtype = _ONNX_TO_OIP[ttype.elem_type]
    dims: list[int] = []
    for d in ttype.shape.dim:
        # dim_value > 0 is fixed; dim_param / unset is dynamic.
        dims.append(d.dim_value if d.HasField("dim_value") and d.dim_value > 0 else -1)
    return TensorSpec(vi.name, datatype, dtype, tuple(dims))


def sha256_of(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class OnnxModel:
    def __init__(self, path: str):
        try:
            proto = onnx.load(path)
            onnx.checker.check_model(proto)
        except FileNotFoundError:
            raise
        except Exception as exc:  # broken / truncated file
            raise ModelLoadError(f"cannot load ONNX model from {path}: {exc}") from exc

        initializers = {init.name for init in proto.graph.initializer}
        self.inputs = [
            _spec_from_value_info(vi) for vi in proto.graph.input if vi.name not in initializers
        ]
        self.outputs = [_spec_from_value_info(vi) for vi in proto.graph.output]
        if not self.inputs or not self.outputs:
            raise ModelLoadError("model has no inputs or no outputs")
        self.path = path
        self.sha256 = sha256_of(path)
        self._session = ReferenceEvaluator(proto)
        # ReferenceEvaluator is not documented as thread-safe; FastAPI runs sync
        # handlers in a thread pool, so serialize calls. The model is tiny.
        self._lock = threading.Lock()

    def warmup(self) -> None:
        feeds = {}
        for spec in self.inputs:
            shape = tuple(1 if d == -1 else d for d in spec.shape)
            feeds[spec.name] = np.zeros(shape, dtype=spec.dtype)
        self.run(feeds)

    def run(self, feeds: dict[str, np.ndarray], output_names: list[str] | None = None) -> dict[str, np.ndarray]:
        names = output_names or [o.name for o in self.outputs]
        with self._lock:
            results = self._session.run(names, feeds)
        return {n: np.asarray(r) for n, r in zip(names, results)}


def oip_datatype_of(arr: np.ndarray) -> str:
    return _NP_TO_OIP.get(arr.dtype, "FP32")
