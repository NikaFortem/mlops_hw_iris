"""Builds a stand-in iris model with the same signature as the HF model
(input "input" FP32 [batch, 4] -> output "output" FP32 [batch, 3], softmax).

Used only when the real file is not available (e.g. offline). In CI the tests
run against the real model downloaded from Hugging Face.

    python tests/make_test_model.py /tmp/iris.onnx
"""

from __future__ import annotations

import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

# A few hand-picked, standardized iris-like points per class, enough to give
# the stand-in model sensible behaviour for tests.
_CENTERS = np.array(
    [[-1.0, 0.9, -1.3, -1.3],   # setosa
     [0.1, -0.7, 0.3, 0.2],     # versicolor
     [1.0, 0.0, 1.0, 1.1]],     # virginica
    dtype=np.float32,
)


def build(path: str, dynamic_batch: bool = True) -> None:
    rng = np.random.default_rng(0)
    x = np.concatenate([c + 0.3 * rng.standard_normal((50, 4)) for c in _CENTERS]).astype(np.float32)
    y = np.repeat(np.arange(3), 50)

    # multinomial logistic regression trained with plain gradient descent
    w = np.zeros((4, 3), np.float32)
    b = np.zeros(3, np.float32)
    onehot = np.eye(3, dtype=np.float32)[y]
    for _ in range(500):
        logits = x @ w + b
        p = np.exp(logits - logits.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        g = (p - onehot) / len(x)
        w -= 0.5 * x.T @ g
        b -= 0.5 * g.sum(0)

    batch = "batch" if dynamic_batch else 1
    graph = helper.make_graph(
        [
            helper.make_node("Gemm", ["input", "W", "B"], ["logits"]),
            helper.make_node("Softmax", ["logits"], ["output"], axis=1),
        ],
        "iris_standin",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [batch, 4])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [batch, 3])],
        [numpy_helper.from_array(w, "W"), numpy_helper.from_array(b, "B")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, path)


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else "iris.onnx")
